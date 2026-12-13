"""Count native opens, independently of machine speed and helper startup time."""

import asyncio
import sqlite3
from types import SimpleNamespace

import pytest

from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.app_manual_sync import poll_enrolled_notes_deletions

SCOPE = dict(
    server_profile_id="home", authenticated_principal_id="user", workspace_scope=None
)


@pytest.fixture
def enrolled(tmp_path, monkeypatch):
    repo = SyncStateRepository(tmp_path / "state.db")
    repo.set_sync_v2_profile_state(
        **SCOPE,
        profile_mode="local_first_sync",
        device_id="desktop",
        dataset_id="first",
    )
    connections = []
    original = repo._open_connection

    def track():
        conn = original()
        connections.append(conn)
        return conn

    monkeypatch.setattr(repo, "_open_connection", track)
    return repo, connections


def assert_closed(conn):
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")


@pytest.mark.asyncio
async def test_timer_uses_one_profile_reader_per_callback_and_retires_it(enrolled):
    repo, connections = enrolled
    reads = []

    async def poll(*args):
        for _ in range(3):
            reads.append(repo.get_sync_v2_profile_state(**SCOPE)["dataset_id"])
            await asyncio.sleep(0)

    control = SimpleNamespace(
        state_repository=repo,
        poll_automatic_notes=poll,
        poll_automatic_chat=poll,
        poll_automatic_media=poll,
        poll_automatic_reading=poll,
        poll_automatic_collections=poll,
        poll_automatic_prompts=poll,
        poll_automatic_research=poll,
    )
    jobs = []
    app = SimpleNamespace(
        chachanotes_db=object(),
        server_sync_service=SimpleNamespace(
            state_repository=repo, reconcile_library_note_purges=poll
        ),
        manual_sync_control_service=control,
        reading_bookmark_sync=control,
        screen_stack=[],
        run_worker=lambda work, **kwargs: jobs.append(work),
    )
    poll_enrolled_notes_deletions(app)
    await jobs.pop()
    assert reads == ["first"] * 24
    assert len(connections) == 8
    for conn in connections:
        assert_closed(conn)


@pytest.mark.asyncio
async def test_reader_observes_commits_and_rejects_cross_task_and_thread_reuse(
    enrolled,
):
    from tldw_chatbook.Sync_Interop.sync_state_repository import automatic_profile_reads

    repo, connections = enrolled

    def read():
        return repo.get_sync_v2_profile_state(**SCOPE)["dataset_id"]

    async def child():
        return read()

    with automatic_profile_reads(repo):
        assert not connections
        assert read() == "first"
        [reader] = connections
        assert reader.execute("PRAGMA query_only").fetchone()[0] == 1
        assert not reader.in_transaction
        assert await asyncio.create_task(child()) == "first"
        assert_closed(connections[-1])

        def worker():
            assert read() == "first"
            assert_closed(connections[-1])

        await asyncio.to_thread(worker)
        assert len(connections) == 3
        repo.set_sync_v2_profile_state(
            **SCOPE,
            profile_mode="local_first_sync",
            device_id="desktop",
            dataset_id="replacement",
        )
        count = len(connections)
        assert read() == "replacement"
        assert len(connections) == count
        assert not reader.in_transaction
    assert_closed(reader)


def test_reader_fails_closed_on_replacement_and_maintenance(enrolled, monkeypatch):
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Backup_Recovery.participants import repository_participant
    from tldw_chatbook.Sync_Interop.sync_state_repository import automatic_profile_reads

    repo, connections = enrolled
    with automatic_profile_reads(repo):
        repo.get_sync_v2_profile_state(**SCOPE)
        with monkeypatch.context() as patch:
            patch.setattr(repository_participant(repo), "closed", True)
            with pytest.raises(RecoveryRequired):
                repo.get_sync_v2_profile_state(**SCOPE)
        # Simulate a path swap without renaming an open SQLite database.
        other = repo.db_path.with_name("other.db")
        other.touch()
        original = type(other).lstat
        with monkeypatch.context() as patch:
            patch.setattr(
                type(other),
                "lstat",
                lambda path: original(other if path == repo.db_path else path),
            )
            with pytest.raises(sqlite3.OperationalError, match="file changed"):
                repo.get_sync_v2_profile_state(**SCOPE)
    assert_closed(connections[0])


@pytest.mark.asyncio
async def test_cancellation_retires_reader_and_leaves_other_callers_unchanged(enrolled):
    from tldw_chatbook.Sync_Interop.sync_state_repository import automatic_profile_reads

    repo, connections = enrolled
    ready = asyncio.Event()

    async def run():
        with automatic_profile_reads(repo):
            repo.get_sync_v2_profile_state(**SCOPE)
            ready.set()
            await asyncio.Future()

    task = asyncio.create_task(run())
    await asyncio.wait_for(ready.wait(), timeout=15)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert_closed(connections[0])
    repo.get_sync_v2_profile_state(**SCOPE)
    assert len(connections) == 2
    assert_closed(connections[1])


@pytest.mark.asyncio
async def test_automatic_native_workers_own_a_reader_until_physical_return(
    enrolled, monkeypatch
):
    from contextlib import nullcontext

    from tldw_chatbook.Sync_Interop import (
        manual_chat,
        media_originals,
        notes_purge_sync,
    )
    from tldw_chatbook.Sync_Interop.sync_state_repository import automatic_profile_reads

    repo, connections = enrolled

    def check():
        assert repo.get_sync_v2_profile_state(**SCOPE)["dataset_id"] == "first"

    def attach(*args, **kwargs):
        check()
        check()

    monkeypatch.setattr(notes_purge_sync, "_selected_library", attach)
    source = SimpleNamespace(db=object(), check=check)
    media = SimpleNamespace(transaction=lambda **kwargs: nullcontext())

    def worker():
        manual_chat._local(source, check)
        assert_closed(connections[-1])
        with media_originals._write(media, check):
            pass
        assert_closed(connections[-1])
        notes_purge_sync.for_library_database(None, None)
        assert_closed(connections[-1])

    with automatic_profile_reads(repo):
        check()
        await asyncio.to_thread(worker)
        check()
    assert len(connections) == 4
    # The same paths outside automatic dispatch keep the original ownership.
    await asyncio.to_thread(worker)
    assert len(connections) == 10
