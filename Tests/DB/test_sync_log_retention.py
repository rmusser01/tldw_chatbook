"""Time-based ``sync_log`` retention (task-34389, ADR-229).

The reachability retention from task-19564 bounds ``sync_log`` to the rows
its readers can reach, but the frontier rows of live entities still live
forever, and the media DB journal has no reachability bound at all -- the
prune APIs shipped with zero production callers. task-34389 adds the missing
half: a time-based window (default 90 days, ``[sync]
sync_log_retention_days``, ``0`` disables) swept by one parameterized
``DELETE`` per store, wired into the app's post-startup maintenance path
(next to change-review retention).

What this pins:

* Both stores' ``delete_sync_log_entries_older_than`` delete ONLY rows
  strictly older than the cutoff, including rows written by the real
  trigger/``_log_sync_event`` paths (so the ISO ``YYYY-MM-DDTHH:MM:SS.mmmZ``
  timestamp shapes are what actually get compared).
* A row at exactly the cutoff survives (strictly-older semantics).
* The app-level pass reads the config knob, prunes BOTH stores in one pass,
  and ``0`` -- the documented off-switch -- touches neither.
* The shipped config carries the knob and a fresh profile resolves its
  default through the real loader.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import tomllib
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger as loguru_logger

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

OLD_TS = "2020-01-01T00:00:00.000Z"


def _cutoff(days: int = 90) -> str:
    """The cutoff string the app pass computes (mirrors app.py)."""
    return (
        datetime.now(timezone.utc) - timedelta(days=days)
    ).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


@pytest.fixture()
def chacha_db(tmp_path: Path) -> CharactersRAGDB:
    database = CharactersRAGDB(tmp_path / "sync_retention.db", "retention_client")
    try:
        yield database
    finally:
        database.close_connection()


@pytest.fixture()
def media_db(tmp_path: Path) -> MediaDatabase:
    # File-backed on purpose: the app pass runs the DELETE on a worker
    # thread, and MediaDatabase keeps thread-local connections, so an
    # in-memory DB would be a different (empty) database over there --
    # production DBs are file-backed, and so is this fixture.
    database = MediaDatabase(db_path=str(tmp_path / "media_sync_retention.db"), client_id="retention_client")
    try:
        yield database
    finally:
        database.close_connection()


@pytest.fixture()
def dreams_db(tmp_path: Path):
    from tldw_chatbook.DB.Dreams_DB import DreamsDB

    database = DreamsDB(tmp_path / "dreams.sqlite", "retention_client")
    try:
        yield database
    finally:
        database.close_all()


@pytest.fixture()
def guardian_db(tmp_path: Path):
    from tldw_chatbook.DB.Guardian_DB import GuardianDB

    database = GuardianDB(tmp_path / "guardian.sqlite", "retention_client")
    try:
        yield database
    finally:
        database.close()


def _media_log_event(db: MediaDatabase, entity_uuid: str, version: int = 1) -> None:
    """Write one sync event through the real production logging path."""
    with db.transaction() as conn:
        db._log_sync_event(
            conn,
            entity="Media",
            entity_uuid=entity_uuid,
            operation="create",
            version=version,
            payload={"uuid": entity_uuid, "content": "payload body"},
        )


# ---------------------------------------------------------------------------
# ChaChaNotes_DB.delete_sync_log_entries_older_than
# ---------------------------------------------------------------------------
def test_chachanotes_prune_deletes_only_rows_older_than_cutoff(
    chacha_db: CharactersRAGDB,
):
    """Rows backdated past the window leave; fresh trigger-written rows stay."""
    cutoff = _cutoff()
    conversation_id = chacha_db.add_conversation(
        {"title": "retention probe", "character_id": 1}
    )
    fresh_message_id = chacha_db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "fresh body",
        }
    )

    total_rows = chacha_db.execute_query(
        "SELECT COUNT(*) AS n FROM sync_log"
    ).fetchone()["n"]
    assert total_rows > 0

    # Backdate everything EXCEPT the fresh message's rows, via direct SQL.
    chacha_db.execute_query(
        "UPDATE sync_log SET timestamp = ? WHERE NOT (entity = 'messages' "
        "AND entity_id = ?)",
        (OLD_TS, fresh_message_id),
        commit=True,
    )
    backdated = chacha_db.execute_query(
        "SELECT COUNT(*) AS n FROM sync_log WHERE timestamp < ?",
        (cutoff,),
    ).fetchone()["n"]
    assert backdated > 0

    deleted = chacha_db.delete_sync_log_entries_older_than(cutoff)

    assert deleted == backdated
    # Compare in SQL: the DATETIME column comes back as a Python datetime.
    stale_left = chacha_db.execute_query(
        "SELECT COUNT(*) AS n FROM sync_log WHERE timestamp < ?",
        (cutoff,),
    ).fetchone()["n"]
    assert stale_left == 0
    remaining = chacha_db.execute_query(
        "SELECT COUNT(*) AS n FROM sync_log"
    ).fetchone()["n"]
    assert remaining > 0, "the fresh message's sync rows must survive"


def test_chachanotes_prune_keeps_row_at_exact_cutoff(chacha_db: CharactersRAGDB):
    """Strictly-older semantics: a row stamped exactly AT the cutoff survives."""
    cutoff = _cutoff()
    with chacha_db.transaction() as conn:
        conn.execute(
            "INSERT INTO sync_log(entity, entity_id, operation, timestamp, "
            "client_id, version, payload) VALUES('messages', 'm-boundary', "
            "'create', ?, 'retention_client', 1, '{}')",
            (cutoff,),
        )
        conn.execute(
            "INSERT INTO sync_log(entity, entity_id, operation, timestamp, "
            "client_id, version, payload) VALUES('messages', 'm-ancient', "
            "'create', ?, 'retention_client', 1, '{}')",
            (OLD_TS,),
        )

    deleted = chacha_db.delete_sync_log_entries_older_than(cutoff)

    assert deleted == 1
    survivors = {
        row["entity_id"]
        for row in chacha_db.execute_query(
            "SELECT entity_id FROM sync_log"
        ).fetchall()
    }
    # Membership, not an exact set: a fresh profile seeds its own (current-
    # timestamp) rows, which legitimately survive.
    assert "m-boundary" in survivors
    assert "m-ancient" not in survivors


def test_chachanotes_prune_writes_still_land_after_prune(
    chacha_db: CharactersRAGDB,
):
    """Pruning is a pure DELETE: triggers keep emitting afterwards."""
    chacha_db.delete_sync_log_entries_older_than(OLD_TS)
    conversation_id = chacha_db.add_conversation(
        {"title": "post-prune", "character_id": 1}
    )
    hits = chacha_db.execute_query(
        "SELECT COUNT(*) AS n FROM sync_log WHERE entity = 'conversations' "
        "AND entity_id = ?",
        (conversation_id,),
    ).fetchone()["n"]
    assert hits >= 1


@pytest.mark.parametrize("bad_cutoff", ["", None, 123])
def test_chachanotes_prune_rejects_invalid_cutoff(
    chacha_db: CharactersRAGDB, bad_cutoff
):
    with pytest.raises(ValueError):
        chacha_db.delete_sync_log_entries_older_than(bad_cutoff)


# ---------------------------------------------------------------------------
# Client_Media_DB_v2.delete_sync_log_entries_older_than
# ---------------------------------------------------------------------------
def test_media_prune_deletes_only_rows_older_than_cutoff(media_db: MediaDatabase):
    """Events backdated past the window leave; fresh ones stay."""
    for i in range(3):
        _media_log_event(media_db, f"uuid-{i}")

    media_db.execute_query(
        "UPDATE sync_log SET timestamp = ? WHERE entity_uuid IN ('uuid-0', 'uuid-1')",
        (OLD_TS,),
        commit=True,
    )

    deleted = media_db.delete_sync_log_entries_older_than(_cutoff())

    assert deleted == 2
    survivors = {
        row["entity_uuid"]
        for row in media_db.execute_query(
            "SELECT entity_uuid FROM sync_log"
        ).fetchall()
    }
    assert survivors == {"uuid-2"}


def test_media_prune_keeps_row_at_exact_cutoff(media_db: MediaDatabase):
    cutoff = _cutoff()
    media_db.execute_query(
        "INSERT INTO sync_log(entity, entity_uuid, operation, timestamp, "
        "client_id, version, payload) VALUES('Media', 'uuid-boundary', "
        "'create', ?, 'retention_client', 1, '{}')",
        (cutoff,),
        commit=True,
    )

    assert media_db.delete_sync_log_entries_older_than(cutoff) == 0
    assert (
        media_db.execute_query(
            "SELECT COUNT(*) AS n FROM sync_log"
        ).fetchone()["n"]
        == 1
    )


@pytest.mark.parametrize("bad_cutoff", ["", None, 123])
def test_media_prune_rejects_invalid_cutoff(media_db: MediaDatabase, bad_cutoff):
    with pytest.raises(ValueError):
        media_db.delete_sync_log_entries_older_than(bad_cutoff)


# ---------------------------------------------------------------------------
# The app-level pass: TldwCli._perform_sync_log_retention
# ---------------------------------------------------------------------------
def _fake_app(**dbs) -> SimpleNamespace:
    return SimpleNamespace(loguru_logger=loguru_logger, **dbs)


def _run_pass(monkeypatch: pytest.MonkeyPatch, fake_app: SimpleNamespace, days) -> None:
    """Drive LifecycleMixin._perform_sync_log_retention without booting the app."""
    from tldw_chatbook import app_lifecycle as lifecycle_module

    # Patch the name the code actually reads: the pass lives on LifecycleMixin
    # and resolves get_cli_setting in app_lifecycle's namespace (the perf
    # snapshot carried a seam pointing at tldw_chatbook.app, the pre-port
    # home -- patching there silently missed, so the "0 disables" case ran a
    # real 90-day prune and failed).
    monkeypatch.setattr(
        lifecycle_module,
        "get_cli_setting",
        lambda *args, **kwargs: days,
    )
    asyncio.run(
        lifecycle_module.LifecycleMixin._perform_sync_log_retention(fake_app)
    )


def test_app_pass_prunes_both_stores(
    chacha_db: CharactersRAGDB,
    media_db: MediaDatabase,
    monkeypatch: pytest.MonkeyPatch,
):
    """One pass prunes both journals; nothing under the window is touched."""
    chacha_db.add_conversation({"title": "app pass", "character_id": 1})
    chacha_db.execute_query(
        "UPDATE sync_log SET timestamp = ?", (OLD_TS,), commit=True
    )
    _media_log_event(media_db, f"uuid-{uuid.uuid4().hex[:8]}")
    media_db.execute_query(
        "UPDATE sync_log SET timestamp = ?", (OLD_TS,), commit=True
    )

    original_handles = {
        db: set(db._maintenance_participant.connections) for db in (chacha_db, media_db)
    }
    _run_pass(monkeypatch, _fake_app(chachanotes_db=chacha_db, media_db=media_db), 90)
    for db, handles in original_handles.items():
        assert set(db._maintenance_participant.connections) == handles, (
            "retention left a worker-owned native connection after executor join"
        )

    # The contract: NOTHING older than the window survives in either store.
    # (A fresh profile's per-thread connection may legitimately seed new
    # current-timestamp rows during the pass; those are not the target.)
    for db in (chacha_db, media_db):
        stale_left = db.execute_query(
            "SELECT COUNT(*) AS n FROM sync_log WHERE timestamp < ?",
            (_cutoff(),),
        ).fetchone()["n"]
        assert stale_left == 0


def test_app_pass_retires_the_handles_it_opens_on_its_worker_thread(
    chacha_db: CharactersRAGDB,
    media_db: MediaDatabase,
    monkeypatch: pytest.MonkeyPatch,
):
    """TASK-38955: the pass opens a handle per store on a default-executor
    thread. Left open there, its storage lease keeps a backup pause from
    draining, and no close on the UI thread can reach it."""
    from concurrent.futures import ThreadPoolExecutor

    from tldw_chatbook import app_lifecycle as lifecycle_module
    from tldw_chatbook.Backup_Recovery import storage_admission

    def live_leases() -> set:
        with storage_admission._lock:
            return set(storage_admission._live_leases)

    chacha_db.add_conversation({"title": "app pass", "character_id": 1})
    _media_log_event(media_db, f"uuid-{uuid.uuid4().hex[:8]}")
    connections_before = chacha_db.registered_connection_count()
    leases_before = live_leases()
    monkeypatch.setattr(lifecycle_module, "get_cli_setting", lambda *a, **k: 90)
    # Kept alive past the pass, as the app's default pool threads are.
    pool = ThreadPoolExecutor(max_workers=1)

    async def one_pass():
        asyncio.get_running_loop().set_default_executor(pool)
        await lifecycle_module.LifecycleMixin._perform_sync_log_retention(
            _fake_app(chachanotes_db=chacha_db, media_db=media_db)
        )
        return chacha_db.registered_connection_count(), live_leases() - leases_before

    try:
        connections_after, new_leases = asyncio.run(one_pass())
    finally:
        pool.shutdown(wait=True)

    # (registered before, registered after, new live leases)
    assert (connections_before, connections_after, len(new_leases)) == (1, 1, 0)


def _unmount_owner(
    monkeypatch: pytest.MonkeyPatch, *, on_workers_settled=lambda: None, **stores
):
    """A ``LifecycleMixin`` stub around real stores, for a real ``on_unmount``."""
    from unittest.mock import AsyncMock, Mock

    from tldw_chatbook import app_lifecycle as lifecycle_module

    owner = object.__new__(type("_Owner", (lifecycle_module.LifecycleMixin,), {}))
    owner.__dict__.update(
        **stores,
        loguru_logger=Mock(),
        ui_responsiveness_monitor=None,
        _rich_log_handler=None,
        db_status_manager=SimpleNamespace(stop_periodic_updates=Mock()),
        _shutdown_actor_pack_recovery=AsyncMock(return_value=None),
        _shutdown_workflow_session=AsyncMock(),
        _settle_speech_initialization=AsyncMock(return_value=None),
        _stop_served_canvas_control=AsyncMock(),
        _shutdown_app_owned_lifecycles=AsyncMock(),
        _cancel_and_settle_workers=AsyncMock(
            side_effect=lambda *_: on_workers_settled()
        ),
        _close_owned_tts_resources=AsyncMock(),
        _stop_ui_responsiveness_monitor=Mock(),
        _shutdown_ingest_parse_pool=Mock(),
        _stop_footer_status_timers=Mock(),
    )
    monkeypatch.setattr(lifecycle_module, "arm_exit_watchdog", Mock())
    monkeypatch.setattr(lifecycle_module, "persist_event", Mock())
    monkeypatch.setattr(lifecycle_module, "unregister_running_app", Mock())
    monkeypatch.setattr(lifecycle_module.logging, "shutdown", Mock())
    monkeypatch.setattr(
        "tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle."
        "stop_all_server_processes",
        lambda app: [],
    )
    return owner


async def test_app_unmount_retires_both_stores_on_every_thread(
    chacha_db: CharactersRAGDB,
    media_db: MediaDatabase,
    monkeypatch: pytest.MonkeyPatch,
):
    """TASK-38955: quit closed neither store, so their handles and storage
    leases outlived the app, on the UI thread and on worker threads."""
    from concurrent.futures import ThreadPoolExecutor

    from tldw_chatbook.Backup_Recovery import storage_admission
    from tldw_chatbook.Utils.private_paths import lexical_path

    paths = {lexical_path(chacha_db.db_path), lexical_path(media_db.db_path)}

    def store_leases() -> list:
        with storage_admission._lock:
            return [
                lease
                for lease in storage_admission._live_leases
                if lease.resource_path in paths
            ]

    chacha_db.add_conversation({"title": "unmount", "character_id": 1})
    _media_log_event(media_db, f"uuid-{uuid.uuid4().hex[:8]}")
    pool = ThreadPoolExecutor(max_workers=1)
    # A worker-thread handle that nothing on that thread closes.
    await asyncio.get_running_loop().run_in_executor(pool, chacha_db.get_connection)
    assert chacha_db.registered_connection_count() == 2

    # ChaChaNotes handles still registered when the workers settled.
    open_when_workers_settled: list[int] = []
    owner = _unmount_owner(
        monkeypatch,
        on_workers_settled=lambda: open_when_workers_settled.append(
            chacha_db.registered_connection_count()
        ),
        chachanotes_db=chacha_db,
        media_db=media_db,
    )
    try:
        await owner.on_unmount()
        left = (chacha_db.registered_connection_count(), len(store_leases()))
    finally:
        pool.shutdown(wait=True)

    # (registered ChaChaNotes handles, live leases on either store); the
    # stores close after the workers settle, not before.
    assert (left, open_when_workers_settled) == ((0, 0), [2])


def _lease_threads(db) -> list[str]:
    """Threads holding a live storage lease on ``db``'s file."""
    from tldw_chatbook.Backup_Recovery import storage_admission
    from tldw_chatbook.Utils.private_paths import lexical_path

    path = lexical_path(db.db_path)
    with storage_admission._lock:
        return sorted(
            lease.resource_thread.name
            for lease in storage_admission._live_leases
            if lease.resource_path == path
        )


@pytest.mark.parametrize("busy", [False, True], ids=["idle", "active-transaction"])
async def test_app_unmount_retires_idle_evals_and_subscriptions_startup_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: bool
) -> None:
    from tldw_chatbook.DB.Evals_DB import EvalsDB
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB

    evals = EvalsDB(tmp_path / "evals.db")
    subscriptions = SubscriptionsDB(tmp_path / "subscriptions.db")
    stores = ((evals, "connection"), (subscriptions, "conn"))
    handles = [getattr(db._local, slot) for db, slot in stores]
    settled_leases = []
    owner = _unmount_owner(
        monkeypatch,
        on_workers_settled=lambda: settled_leases.append(
            [_lease_threads(db) for db, _ in stores]
        ),
        evaluation_orchestrator=SimpleNamespace(db=evals),
        subscriptions_db=subscriptions,
    )
    try:
        if busy:
            for conn in handles:
                conn.execute("BEGIN")
                conn.execute("CREATE TABLE quit_probe (value INTEGER)")

        await owner.on_unmount()

        assert settled_leases == [[["MainThread"], ["MainThread"]]]
        for (db, slot), conn in zip(stores, handles, strict=True):
            if busy:
                assert getattr(db._local, slot) is conn
                assert conn.in_transaction
                assert conn.execute("SELECT * FROM quit_probe").fetchall() == []
                assert _lease_threads(db) == ["MainThread"]
            else:
                assert getattr(db._local, slot, None) is None
                assert _lease_threads(db) == []
                with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                    conn.execute("SELECT 1")
    finally:
        for db, slot in stores:
            if busy and (conn := getattr(db._local, slot, None)) is not None:
                conn.rollback()
            db.close()


@pytest.mark.parametrize("store", ["media", "dreams", "guardian"])
def test_app_unmount_retires_a_worker_thread_handle_of_each_store(
    store: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    """TASK-39047: a handle media, Dreams or Guardian opened on a pool thread
    (the scope picker's tag lister, an ``asyncio.to_thread`` read) outlived
    the quit with its storage lease, and kept a backup pause from draining.

    TASK-34100.16.1 review v5r2: the tag lister now retires its own handle, so
    a bare read of the same store opens the pool-thread handle this quit test
    needs."""
    from concurrent.futures import ThreadPoolExecutor

    db = request.getfixturevalue(f"{store}_db")
    opens_on_a_pool_thread = {
        "media": lambda: asyncio.to_thread(db.get_keyword_usage_stats),
        "dreams": lambda: asyncio.to_thread(db.list_profile),
        "guardian": lambda: asyncio.to_thread(db.get_meta, "quit"),
    }[store]
    kept = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kept")

    async def quit_after_a_worker_read() -> tuple[list[str], list[str]]:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(kept)
        await opens_on_a_pool_thread()
        opened = _lease_threads(db)
        # The worker stays alive across the quit; the quit hops elsewhere.
        loop.set_default_executor(ThreadPoolExecutor(1, thread_name_prefix="quit"))
        await _unmount_owner(monkeypatch, **{f"{store}_db": db}).on_unmount()
        return opened, _lease_threads(db)

    try:
        opened, left = asyncio.run(quit_after_a_worker_read())
    finally:
        kept.shutdown(wait=True)

    assert "kept_0" in opened
    assert left == []


#: TASK-39117: kernel stores the app holds, by app attribute.
_KERNEL_STORES = {
    "workspace": ("local_workspace_db", "tldw_chatbook.DB.Workspace_DB", "WorkspaceDB"),
    "library_collections": (
        "local_library_collections_db",
        "tldw_chatbook.DB.Library_Collections_DB",
        "LibraryCollectionsDB",
    ),
    "notifications": (
        "client_notifications_db",
        "tldw_chatbook.Notifications.client_notifications_db",
        "ClientNotificationsDB",
    ),
    "calendar": (
        "opened_calendar_db",
        "tldw_chatbook.Calendar_Interop.local_calendar_db",
        "LocalCalendarDB",
    ),
}


def _open_kernel_store(store: str, tmp_path: Path):
    import importlib

    _, module, name = _KERNEL_STORES[store]
    client = () if store == "calendar" else ("retention_client",)
    return getattr(importlib.import_module(module), name)(
        tmp_path / f"{store}.sqlite", *client
    )


@pytest.fixture()
def kernel_store(request: pytest.FixtureRequest, tmp_path: Path):
    database = _open_kernel_store(request.param, tmp_path)
    try:
        yield _KERNEL_STORES[request.param][0], database
    finally:
        database.close()


def test_every_store_that_joins_the_registry_is_closed_at_quit():
    """TASK-48344: joining the registry closes nothing by itself. The calendar
    joined it but was on no quit list. The tests below quit with each store in
    ``_KERNEL_STORES``; the two left out are closed by their owners, further down.
    This finds only modules that call ``_join_connection_registry`` themselves."""
    import tldw_chatbook

    package = Path(tldw_chatbook.__file__).parent
    joined = {
        ".".join(path.relative_to(package.parent).with_suffix("").parts)
        for path in package.rglob("*.py")
        if "self._join_connection_registry(" in path.read_text(encoding="utf-8")
    }
    by_owner = {"tldw_chatbook.DB.AgentRuns_DB", "tldw_chatbook.DB.RAG_Indexing_DB"}

    assert joined - by_owner == {module for _, module, _ in _KERNEL_STORES.values()}


@pytest.mark.parametrize("kernel_store", list(_KERNEL_STORES), indirect=True)
def test_app_unmount_retires_a_worker_thread_handle_of_each_kernel_store(
    kernel_store, monkeypatch: pytest.MonkeyPatch
):
    """TASK-39117: the Workspace, Library Collections and notifications stores
    kept no registry, so the quit closed none of their handles, and one opened
    on a pool thread outlived the app with its storage lease."""
    from concurrent.futures import ThreadPoolExecutor

    attribute, db = kernel_store
    kept = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kept")

    def read() -> None:
        with db.connection() as conn:
            conn.execute("SELECT 1").fetchone()

    async def quit_after_a_worker_read() -> tuple[list[str], list[str]]:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(kept)
        await asyncio.to_thread(read)
        opened = _lease_threads(db)
        loop.set_default_executor(ThreadPoolExecutor(1, thread_name_prefix="quit"))
        await _unmount_owner(monkeypatch, **{attribute: db}).on_unmount()
        return opened, _lease_threads(db)

    try:
        opened, left = asyncio.run(quit_after_a_worker_read())
    finally:
        kept.shutdown(wait=True)

    assert "kept_0" in opened
    assert left == []


@pytest.mark.parametrize("kernel_store", list(_KERNEL_STORES), indirect=True)
async def test_app_unmount_kernel_store_close_never_aborts_a_straggler_write(
    kernel_store,
):
    """TASK-39117: as for media, Dreams and Guardian, a worker writing across
    the quit's idle close keeps its open transaction and commits it, and the
    close returns at once."""
    import threading
    import time
    from unittest.mock import Mock

    from tldw_chatbook import app_lifecycle as lifecycle_module

    attribute, db = kernel_store
    with db.transaction() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS quit_probe (n TEXT NOT NULL)")
    entered, release = threading.Event(), threading.Event()
    outcome: list[str] = []

    def straggler() -> None:
        try:
            with db.transaction() as conn:
                conn.execute("INSERT INTO quit_probe (n) VALUES ('a')")
                entered.set()
                release.wait(20)
                conn.execute("INSERT INTO quit_probe (n) VALUES ('b')")
            outcome.append("committed")
        except Exception as exc:  # noqa: BLE001 - the assertion reports it
            outcome.append(f"{type(exc).__name__}: {exc}")
            entered.set()
        finally:
            db.close()

    writer = threading.Thread(target=straggler)
    writer.start()
    assert entered.wait(5)
    owner = SimpleNamespace(**{attribute: db}, loguru_logger=Mock())
    started = time.monotonic()
    try:
        await lifecycle_module.LifecycleMixin._close_main_databases(owner)
        took = time.monotonic() - started
    finally:
        release.set()
        writer.join(10)

    assert (outcome, _rows(db, "quit_probe"), took < 1.0) == (
        ["committed"],
        2,
        True,
    ), took


@pytest.fixture()
def calendar_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The app's own lazy calendar wiring and quit-time close, without its UI."""
    from unittest.mock import Mock

    from tldw_chatbook import app_lifecycle, app_service_wiring
    from tldw_chatbook.app_calendar_wiring import CalendarServiceWiringMixin

    monkeypatch.setattr(app_service_wiring, "get_user_data_dir", lambda: tmp_path)

    class CalendarApp(app_lifecycle.LifecycleMixin, CalendarServiceWiringMixin):
        loguru_logger = Mock()
        app_config: dict = {}
        service_policy_enforcer = None

    app = CalendarApp()
    yield app
    if (store := getattr(app._local_calendar_service, "_db", None)) is not None:
        store.close_idle_connections()


async def test_app_quit_leaves_no_rows_in_the_calendar_wal(
    calendar_app, tmp_path: Path
):
    """TASK-48344: the quit never closed the calendar store, so an ordinary quit
    left its last rows in the WAL alone, which a restore's rollback ignores."""
    calendar = calendar_app.local_calendar_service.db
    await asyncio.to_thread(calendar.list_external_accounts)
    wal = tmp_path / "tldw_chatbook_calendar.db-wal"
    assert wal.stat().st_size

    await calendar_app._close_main_databases()

    assert not wal.exists() or not wal.stat().st_size


async def test_app_quit_opens_no_calendar_the_session_never_opened(
    calendar_app, tmp_path: Path
):
    """TASK-48344: closing peeks at the lazy slots; it builds and creates nothing."""
    await calendar_app._close_main_databases()
    assert calendar_app._local_calendar_service is None

    assert calendar_app.local_calendar_service is not None  # wired, never opened
    await calendar_app._close_main_databases()

    assert os.listdir(tmp_path) == []


def test_app_unmount_retires_every_agent_runs_handle_through_the_console_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """TASK-39117: the console runtime owns the app's AgentRunsDB and its
    dispose (run by the quit) closed only its own thread's handle, so one an
    agent worker or receipt read opened on a pool thread outlived the app."""
    from concurrent.futures import ThreadPoolExecutor

    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_runtime import (
        ConsoleRuntime,
        dispose_console_runtime,
    )

    app = SimpleNamespace(
        chachanotes_db=SimpleNamespace(db_path=tmp_path / "chat.db"),
        conversation_local_marks_service=None,
    )
    runtime = ConsoleRuntime(app)
    runtime.ensure_agent_bridge(
        store_factory=ConsoleChatStore, provider_gateway_factory=object
    )
    db = runtime._agent_runs_db
    kept = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kept")

    async def quit_after_a_worker_read() -> tuple[list[str], list[str]]:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(kept, db.get_run, "missing")
        opened = _lease_threads(db)
        owner = _unmount_owner(monkeypatch, console_runtime=runtime)

        async def dispose_the_runtime() -> None:
            await dispose_console_runtime(owner)

        # The quit's console step (LifecycleMixin._shutdown_console_runtime
        # ends in this call); the stub skips only its view-worker drain.
        owner._shutdown_app_owned_lifecycles = dispose_the_runtime
        await owner.on_unmount()
        return opened, _lease_threads(db)

    try:
        opened, left = asyncio.run(quit_after_a_worker_read())
    finally:
        kept.shutdown(wait=True)
        db.close()

    assert "kept_0" in opened
    assert left == []


def test_rag_ingest_batch_leaves_no_indexing_handle_for_the_quit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """TASK-39117: the RAG ingest worker closed only its own thread's
    indexing-DB handle after a batch, so one the embedding path opened on a
    pool thread (the attached cache store) outlived the app."""
    from concurrent.futures import ThreadPoolExecutor
    from datetime import UTC, datetime

    from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB
    from tldw_chatbook.RAG_Search.ingestion_indexing import (
        IndexEntry,
        IngestionIndexer,
    )
    from tldw_chatbook.RAG_Search.simplified.data_models import IndexingResult

    db = RAGIndexingDB(tmp_path / "rag_indexing.db")
    embed_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kept")

    class Service:
        """The real batch API; embeddings read the attached cache on a pool."""

        def __init__(self) -> None:
            self.store = None
            self.embeddings = SimpleNamespace(set_embedding_cache_store=self.attach)
            self.vector_store = SimpleNamespace(delete_document=lambda _doc_id: None)
            self.cache = SimpleNamespace(clear=lambda: None)

        def attach(self, store) -> None:
            self.store = store

        async def index_batch_optimized(self, documents, **_kwargs):
            await asyncio.get_running_loop().run_in_executor(
                embed_pool, self.store.get_cached_embeddings, "model", ["digest"]
            )
            return [
                IndexingResult(
                    doc_id=d["id"], chunks_created=1, time_taken=0.0, success=True
                )
                for d in documents
            ]

    indexer = IngestionIndexer(rag_service=Service(), indexing_db=db)
    try:
        assert indexer.submit(
            IndexEntry(
                item_id="1",
                item_type="media",
                last_modified=datetime.now(UTC),
                document={"id": "media_1", "content": "c", "title": "t", "metadata": {}},
            )
        )
        assert indexer.wait_until_idle(30)
        assert indexer.stats()["indexed"] == 1
        asyncio.run(_unmount_owner(monkeypatch).on_unmount())
        left = _lease_threads(db)
    finally:
        indexer.stop()
        embed_pool.shutdown(wait=True)
        db.close_idle_connections()
        db.close()

    assert left == []


@pytest.mark.parametrize("owner", ["agent_runs", "rag_indexing"])
def test_owner_idle_close_never_aborts_a_straggler_write(owner: str, tmp_path: Path):
    """TASK-39117: the console runtime's dispose and the RAG indexing owners
    now close every thread's idle handle; a worker writing across that close
    keeps its open transaction and commits it, and the close returns at once."""
    import threading
    import time

    from Tests.agent_runs_owner import owned_agent_runs_db
    from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB
    from tldw_chatbook.RAG_Search.ingestion_indexing import _retire_indexing_db

    if owner == "agent_runs":
        db = owned_agent_runs_db(tmp_path / "agent_runs.db")
        close = db.close_idle_connections  # what the runtime's dispose runs
    else:
        db = RAGIndexingDB(tmp_path / "rag_indexing.db")

        def close() -> None:
            _retire_indexing_db(db)

    with db.transaction() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS quit_probe (n TEXT NOT NULL)")
    entered, release = threading.Event(), threading.Event()
    outcome: list[str] = []

    def straggler() -> None:
        try:
            with db.transaction() as conn:
                conn.execute("INSERT INTO quit_probe (n) VALUES ('a')")
                entered.set()
                release.wait(20)
                conn.execute("INSERT INTO quit_probe (n) VALUES ('b')")
            outcome.append("committed")
        except Exception as exc:  # noqa: BLE001 - the assertion reports it
            outcome.append(f"{type(exc).__name__}: {exc}")
            entered.set()
        finally:
            db.close()

    writer = threading.Thread(target=straggler)
    writer.start()
    assert entered.wait(5)
    started = time.monotonic()
    try:
        close()
        took = time.monotonic() - started
    finally:
        release.set()
        writer.join(10)
    try:
        rows = _rows(db, "quit_probe")
    finally:
        db.close()

    assert (outcome, rows, took < 1.0) == (["committed"], 2, True), took


@pytest.mark.parametrize("store", ["agent_runs", "library_collections"])
def test_registry_stays_flat_when_a_finite_read_closes_its_own_handle(
    store: str, tmp_path: Path
):
    """TASK-39117 review r12b-rev2: the change-review marker read (AgentRuns)
    and the collections capture setup read (Library Collections) close the
    handle they acquired natively, without unregistering it, so the registry
    grew by one dead connection per read for the whole session."""
    import threading

    from tldw_chatbook.Backup_Recovery.participants import (
        core_cached_connection,
        core_closing,
        core_operation,
    )
    from Tests.agent_runs_owner import owned_agent_runs_db
    from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB

    db = (
        owned_agent_runs_db(tmp_path / "agent_runs.db")
        if store == "agent_runs"
        else LibraryCollectionsDB(tmp_path / "collections.db")
    )
    registry = db._connection_quiescence

    def finite_read() -> None:
        # The shape of console_change_review_read.read and of
        # app_collections_wiring's capture setup read.
        local = db._thread_local
        previous = core_cached_connection(db, getattr(local, "conn", None))
        connection = None
        try:
            with core_operation(db):
                connection = db._held_connection()
                connection.execute("SELECT 1").fetchone()
        finally:
            if connection is not None and connection is not previous:
                with core_closing(db, connection) as allowed:
                    assert allowed
                    connection.close()
                    if getattr(local, "conn", None) is connection:
                        local.conn = None

    try:
        counts = []
        for _ in range(3):
            reader = threading.Thread(target=finite_read)
            reader.start()
            reader.join(10)
            counts.append(registry.connection_count())
        assert db.close_idle_connections()
    finally:
        db.close()

    # The constructor's own handle plus at most the newest read's.
    assert counts[0] == counts[1] == counts[2] <= 2, counts


@pytest.mark.parametrize("owner", ["self_opened", "caller"])
def test_backfill_retires_only_the_indexing_db_it_opened(
    owner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """TASK-39117 review r12b-rev2: ``backfill_semantic_index`` retires, on
    every thread, the indexing DB it opened itself (it never closed it), and
    leaves a caller's DB open."""
    from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB
    from tldw_chatbook.RAG_Search import ingestion_indexing

    db = RAGIndexingDB(tmp_path / "rag_indexing.db")
    monkeypatch.setattr(ingestion_indexing, "semantic_indexing_available", lambda: True)
    monkeypatch.setattr(ingestion_indexing, "_default_indexing_db", lambda: db)
    service = SimpleNamespace(search=lambda *a, **k: [], vector_store=SimpleNamespace())

    try:
        summary = asyncio.run(
            ingestion_indexing.backfill_semantic_index(
                rag_service=service,
                indexing_db=db if owner == "caller" else None,
                item_types=(),
            )
        )
        left = _lease_threads(db)
    finally:
        db.close_idle_connections()
        db.close()

    assert summary["status"] == "ok"
    assert left == ([] if owner == "self_opened" else ["MainThread"])


def _loop_gaps() -> tuple[list[float], asyncio.Task]:
    """Record the event loop's gaps between 20 ms ticks."""
    import time

    gaps: list[float] = []

    async def ticker() -> None:
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.02)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    return gaps, asyncio.create_task(ticker())


async def test_app_unmount_store_close_never_aborts_a_straggler_write(
    chacha_db: CharactersRAGDB,
):
    """TASK-38955 review: a worker can outlive the unmount's cancel grace.
    A waiting quiescence barrier made its next statement raise and rolled its
    transaction back; the quit close must never abort a write."""
    import threading
    from unittest.mock import Mock

    from tldw_chatbook import app_lifecycle as lifecycle_module

    chacha_db.get_connection().execute(
        "CREATE TABLE IF NOT EXISTS quit_probe (n INTEGER NOT NULL)"
    )
    stop, running = threading.Event(), threading.Event()
    errors: list[str] = []
    committed = [0]

    def straggler() -> None:
        try:
            while not stop.is_set():
                with chacha_db.transaction() as cursor:
                    cursor.execute("INSERT INTO quit_probe (n) VALUES (?)", (committed[0],))
                    cursor.execute("INSERT INTO quit_probe (n) VALUES (?)", (committed[0],))
                committed[0] += 1
                running.set()
        except Exception as exc:  # noqa: BLE001 - the assertion reports it
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            chacha_db.close_connection()

    writer = threading.Thread(target=straggler)
    writer.start()
    assert running.wait(5)
    owner = SimpleNamespace(chachanotes_db=chacha_db, loguru_logger=Mock())
    try:
        await lifecycle_module.LifecycleMixin._close_main_databases(owner)
        await asyncio.sleep(0.2)  # the straggler keeps writing past the close
    finally:
        stop.set()
        writer.join(10)

    rows = chacha_db.get_connection().execute(
        "SELECT COUNT(*) FROM quit_probe"
    ).fetchone()[0]
    assert (errors, rows) == ([], 2 * committed[0])


_STRAGGLER_WRITES = {
    "media": ("quit_probe", "INSERT INTO quit_probe (n) VALUES (?)"),
    "dreams": (
        "dream_seen_items",
        (
            "INSERT INTO dream_seen_items (url, title_digest, first_seen, last_seen)"
            " VALUES (?, 'digest', 'now', 'now')"
        ),
    ),
    "guardian": (
        "guardian_meta",
        "INSERT INTO guardian_meta (key, value) VALUES (?, 'v')",
    ),
}


def _rows(db, table: str) -> int:
    with db.transaction() as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


@pytest.mark.parametrize("store", ["media", "dreams", "guardian"])
async def test_app_unmount_store_close_never_aborts_a_straggler_write_in_each_store(
    store: str, request: pytest.FixtureRequest
):
    """TASK-39047: the quit's idle close of media, Dreams and Guardian, as for
    ChaChaNotes above. A worker writing across the close keeps its open
    transaction and commits it, and the close returns at once."""
    import threading
    import time
    from unittest.mock import Mock

    from tldw_chatbook import app_lifecycle as lifecycle_module

    db = request.getfixturevalue(f"{store}_db")
    table, insert = _STRAGGLER_WRITES[store]
    if store == "media":  # Dreams and Guardian refuse a table their schema lacks
        with db.transaction() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS quit_probe (n INTEGER NOT NULL)")
    rows_before = _rows(db, table)
    entered, release = threading.Event(), threading.Event()
    outcome: list[str] = []

    def straggler() -> None:
        try:
            with db.transaction() as conn:
                conn.execute(insert, ("a",))
                entered.set()
                release.wait(20)
                conn.execute(insert, ("b",))
            outcome.append("committed")
        except Exception as exc:  # noqa: BLE001 - the assertion reports it
            outcome.append(f"{type(exc).__name__}: {exc}")
            entered.set()
        finally:
            db.close()

    writer = threading.Thread(target=straggler)
    writer.start()
    assert entered.wait(5)
    owner = SimpleNamespace(**{f"{store}_db": db}, loguru_logger=Mock())
    started = time.monotonic()
    try:
        await lifecycle_module.LifecycleMixin._close_main_databases(owner)
        took = time.monotonic() - started
    finally:
        release.set()
        writer.join(10)

    assert (outcome, _rows(db, table) - rows_before, took < 1.0) == (
        ["committed"],
        2,
        True,
    ), took


@pytest.mark.parametrize("store", ["media", "dreams", "guardian"])
def test_idle_close_refuses_while_a_getter_is_opening_a_handle(
    store: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    """TASK-39047: a getter holds a registry acquisition while it opens or
    reuses a handle, so the idle close cannot close one it is returning. The
    getter is called raw here, outside any core operation."""
    import threading

    from tldw_chatbook.DB import Client_Media_DB_v2 as media_module

    db = request.getfixturevalue(f"{store}_db")
    opening, release = threading.Event(), threading.Event()
    if store == "media":
        real, owner, name, get = (
            media_module.connect_private_sqlite,
            media_module,
            "connect_private_sqlite",
            db.get_connection,
        )
    else:
        real, owner, name, get = (
            db._open_connection,
            db,
            "_open_connection",
            db._held_connection,
        )

    def slow_open(*args, **kwargs):
        opening.set()
        release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, slow_open)

    def open_on_a_worker() -> None:
        try:
            get()
        finally:
            db.close()

    worker = threading.Thread(target=open_on_a_worker)
    worker.start()
    try:
        assert opening.wait(5)
        while_opening = db.close_idle_connections()
    finally:
        release.set()
        worker.join(10)

    assert (while_opening, db.close_idle_connections()) == (False, True)


def test_kernel_idle_close_is_a_no_op_for_a_store_without_a_registry(tmp_path):
    """TASK-39047 review: only Dreams and Guardian keep a registry; the idle
    close of any other kernel store raised AttributeError."""
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    db = WorkspaceDB(tmp_path / "workspace.sqlite")
    try:
        assert db.close_idle_connections() is True
    finally:
        db.close()


@contextmanager
def _raw_handle_in_a_core_operation(db):
    """A raw handle held inside a counted core operation, outside a transaction."""
    from tldw_chatbook.Backup_Recovery.participants import core_operation

    if isinstance(db, (CharactersRAGDB, MediaDatabase)):
        with core_operation(db):
            yield db.get_connection()
    else:
        with db.connection() as conn:  # the kernel's own counted scope
            yield conn


@pytest.mark.parametrize(
    "store", ["chachanotes", "media", "dreams", "guardian", *_KERNEL_STORES]
)
async def test_app_unmount_store_close_skips_a_store_with_a_core_operation_running(
    store: str, request: pytest.FixtureRequest, tmp_path: Path
):
    """TASK-39047, TASK-39048: a worker inside a core operation holds a raw
    handle between two statements, with no transaction open. The quit close
    must leave the store to close with the process; closing the handle under
    it raised ``ProgrammingError: Cannot operate on a closed database``."""
    import threading
    from unittest.mock import Mock

    from tldw_chatbook import app_lifecycle as lifecycle_module

    attribute = f"{store}_db"
    if store in _KERNEL_STORES:
        attribute, db = _KERNEL_STORES[store][0], _open_kernel_store(store, tmp_path)
        request.addfinalizer(db.close)
    else:
        db = request.getfixturevalue("chacha_db" if store == "chachanotes" else attribute)
    held, release = threading.Event(), threading.Event()
    outcome: list[str] = []

    def straggler() -> None:
        try:
            with _raw_handle_in_a_core_operation(db) as conn:
                conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchall()
                held.set()
                release.wait(20)
                conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchall()
            outcome.append("read twice")
        except Exception as exc:  # noqa: BLE001 - the assertion reports it
            outcome.append(f"{type(exc).__name__}: {exc}")
            held.set()
        finally:
            db.close()

    writer = threading.Thread(target=straggler)
    writer.start()
    assert held.wait(20)
    logger = Mock()
    owner = SimpleNamespace(**{attribute: db}, loguru_logger=logger)
    try:
        await lifecycle_module.LifecycleMixin._close_main_databases(owner)
    finally:
        release.set()
        writer.join(10)

    label = {"chachanotes": "ChaChaNotes"}.get(store, store.replace("_", " ").title())
    assert (outcome, [call.args[0] for call in logger.info.call_args_list]) == (
        ["read twice"],
        [f"{label} still in use at quit; its handles close with the process"],
    )


@pytest.mark.parametrize("window", ["after-getter", "before-fetch"])
async def test_app_unmount_store_close_never_breaks_a_bare_media_read(
    window: str, media_db: MediaDatabase, monkeypatch: pytest.MonkeyPatch
):
    """TASK-39118: a media read outside ``transaction()`` held nothing after
    its getter returned, so the quit's idle close could land before its
    statement (``DatabaseError``) or before its fetch (``ProgrammingError``).
    It must complete, and the close skip media and say so."""
    import threading
    from unittest.mock import Mock

    from tldw_chatbook import app_lifecycle as lifecycle_module

    with media_db.transaction() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS quit_probe (n INTEGER NOT NULL)")
        conn.execute("INSERT INTO quit_probe (n) VALUES (1), (2)")
    paused, release = threading.Event(), threading.Event()
    outcome: list[object] = []
    real_get = media_db.get_connection

    def get_then_pause():
        conn = real_get()
        if threading.current_thread() is reader and window == "after-getter":
            paused.set()
            release.wait(20)
        return conn

    monkeypatch.setattr(media_db, "get_connection", get_then_pause)

    def read() -> None:
        try:
            cursor = media_db.execute_query("SELECT n FROM quit_probe ORDER BY n")
            if window == "before-fetch":
                paused.set()
                release.wait(20)
            outcome.append([row[0] for row in cursor.fetchall()])
        except Exception as exc:  # noqa: BLE001 - the assertion reports it
            outcome.append(f"{type(exc).__name__}: {exc}")
            paused.set()
        finally:
            media_db.close_connection()

    reader = threading.Thread(target=read)
    reader.start()
    assert paused.wait(5)
    owner = SimpleNamespace(media_db=media_db, loguru_logger=Mock())
    try:
        await lifecycle_module.LifecycleMixin._close_main_databases(owner)
    finally:
        release.set()
        reader.join(10)

    assert (outcome, [call.args[0] for call in owner.loguru_logger.info.call_args_list]) == (
        [[1, 2]],
        ["Media still in use at quit; its handles close with the process"],
    )


async def test_app_unmount_store_close_skips_a_busy_store_without_blocking(
    chacha_db: CharactersRAGDB,
):
    """TASK-38955 review: a straggler mid-transaction, holding the WAL write
    lock. The close must not wait for it, freeze the loop (the UI-thread
    close's checkpoint used to wait out busy_timeout, 15 s) or abort it; the
    busy store is left to close with the process."""
    import threading
    import time
    from unittest.mock import Mock

    from tldw_chatbook import app_lifecycle as lifecycle_module

    chacha_db.add_conversation({"title": "ui handle", "character_id": 1})
    chacha_db.get_connection().execute(
        "CREATE TABLE IF NOT EXISTS quit_probe (n INTEGER NOT NULL)"
    )
    entered, release = threading.Event(), threading.Event()
    outcome: list[str] = []

    def stuck_writer() -> None:
        try:
            with chacha_db.transaction() as cursor:
                cursor.execute("INSERT INTO quit_probe (n) VALUES (1)")
                entered.set()
                release.wait(20)
            outcome.append("committed")
        except Exception as exc:  # noqa: BLE001 - the assertion reports it
            outcome.append(f"{type(exc).__name__}: {exc}")
            entered.set()
        finally:
            chacha_db.close_connection()

    writer = threading.Thread(target=stuck_writer)
    writer.start()
    assert entered.wait(5)
    gaps, beat = _loop_gaps()
    await asyncio.sleep(0.1)
    owner = SimpleNamespace(chachanotes_db=chacha_db, loguru_logger=Mock())
    started = time.monotonic()
    try:
        await lifecycle_module.LifecycleMixin._close_main_databases(owner)
        took = time.monotonic() - started
        await asyncio.sleep(0.05)
    finally:
        beat.cancel()
        release.set()
        writer.join(10)

    assert (took < 1.0, max(gaps) < 1.0, outcome) == (True, True, ["committed"]), (
        took,
        max(gaps),
    )
    assert chacha_db.registered_connection_count() >= 1  # left for process exit


async def test_app_unmount_ui_close_bounds_its_checkpoint_wait(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    """TASK-38955 review: a UI-thread handle opened while the idle close ran
    on its worker is closed on the loop, and that close checkpoints. With
    another connection holding the write lock it waited out busy_timeout
    (15 s); the quit close bounds the wait."""
    import sqlite3
    import time
    from unittest.mock import Mock

    from tldw_chatbook import app_lifecycle as lifecycle_module

    chacha_db.add_conversation({"title": "ui handle", "character_id": 1})
    chacha_db.get_connection().execute(
        "CREATE TABLE IF NOT EXISTS quit_probe (n INTEGER NOT NULL)"
    )
    # Stands in for an idle close that finished before the UI handle opened.
    monkeypatch.setattr(chacha_db, "close_idle_connections", lambda: True)
    holder = sqlite3.connect(chacha_db.db_path_str, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("INSERT INTO quit_probe (n) VALUES (1)")
    gaps, beat = _loop_gaps()
    await asyncio.sleep(0.1)
    owner = SimpleNamespace(chachanotes_db=chacha_db, loguru_logger=Mock())
    started = time.monotonic()
    try:
        await lifecycle_module.LifecycleMixin._close_main_databases(owner)
        took = time.monotonic() - started
        await asyncio.sleep(0.05)
    finally:
        beat.cancel()
        holder.rollback()
        holder.close()

    bound = lifecycle_module._QUIT_CLOSE_BUSY_SECONDS
    assert (took < bound + 1.0, max(gaps) < bound + 1.0) == (True, True), (
        took,
        max(gaps),
    )

def test_app_pass_zero_disables(
    chacha_db: CharactersRAGDB,
    media_db: MediaDatabase,
    monkeypatch: pytest.MonkeyPatch,
):
    """``[sync] sync_log_retention_days = 0`` is the documented off-switch."""
    chacha_db.add_conversation({"title": "keep everything", "character_id": 1})
    chacha_db.execute_query(
        "UPDATE sync_log SET timestamp = ?", (OLD_TS,), commit=True
    )
    _media_log_event(media_db, f"uuid-{uuid.uuid4().hex[:8]}")
    media_db.execute_query(
        "UPDATE sync_log SET timestamp = ?", (OLD_TS,), commit=True
    )

    _run_pass(monkeypatch, _fake_app(chachanotes_db=chacha_db, media_db=media_db), 0)

    # Ancient rows are all still there: the pass never ran a DELETE.
    for db in (chacha_db, media_db):
        stale_left = db.execute_query(
            "SELECT COUNT(*) AS n FROM sync_log WHERE timestamp < ?",
            (_cutoff(),),
        ).fetchone()["n"]
        assert stale_left > 0


def test_app_pass_skips_missing_dbs(monkeypatch: pytest.MonkeyPatch):
    """A store that is not open (media_db is per-host, may be None) is skipped."""

    class RecordingDB:
        def __init__(self):
            self.cutoffs: list[str] = []

        def delete_sync_log_entries_older_than(self, cutoff: str) -> int:
            self.cutoffs.append(cutoff)
            return 5

    recording = RecordingDB()
    _run_pass(monkeypatch, _fake_app(chachanotes_db=recording, media_db=None), 90)
    assert len(recording.cutoffs) == 1
    # The cutoff is the ISO-Z shape both journals store.
    assert recording.cutoffs[0].endswith("Z")
    assert "T" in recording.cutoffs[0]


def test_app_pass_invalid_config_value_is_contained(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    """A garbage knob value logs and skips; it never raises out of the pass."""
    chacha_db.add_conversation({"title": "invalid knob", "character_id": 1})
    before = chacha_db.execute_query(
        "SELECT COUNT(*) AS n FROM sync_log"
    ).fetchone()["n"]

    _run_pass(
        monkeypatch,
        _fake_app(chachanotes_db=chacha_db, media_db=None),
        "not-a-number",
    )

    assert (
        chacha_db.execute_query("SELECT COUNT(*) AS n FROM sync_log").fetchone()["n"]
        == before
    )


# ---------------------------------------------------------------------------
# The shipped config carries the knob (Tests/test_config_chunking_defaults shape)
# ---------------------------------------------------------------------------
def test_config_template_ships_sync_section():
    from tldw_chatbook import config as config_module

    template = tomllib.loads(config_module.CONFIG_TOML_CONTENT)

    assert template["sync"]["sync_log_retention_days"] == 90


def test_default_config_tree_carries_sync_section():
    from tldw_chatbook import config as config_module

    assert config_module.DEFAULT_CONFIG_FROM_TOML["sync"]["sync_log_retention_days"] == 90


def test_real_loader_resolves_sync_retention_default(tmp_path, monkeypatch):
    """A fresh profile (missing config file) still resolves the knob."""
    from Tests.Backup_Recovery.config_test_support import select_config_source

    # Select the fresh profile through the ADR-126-compliant seam: a raw
    # TLDW_CONFIG_PATH redirect fails the config-participant admission closed
    # (RecoveryRequired) because the imported source stays bound to the
    # bootstrap selection. select_config_source installs an independent
    # source module, exactly as Tests/test_config_chunking_defaults.py does.
    source = select_config_source(monkeypatch, tmp_path / "missing-config.toml")

    settings = source.load_settings(force_reload=True)

    assert settings["sync"]["sync_log_retention_days"] == 90
    assert source.get_cli_setting("sync", "sync_log_retention_days", None) == 90
