"""Reading List timer admission using durable profiles and native Collections."""

import asyncio
from contextlib import contextmanager
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Sync_Interop.automatic_library import enrolled_library
from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.Library.collections_capture_repository import (
    CollectionsCaptureRepository,
)
from tldw_chatbook.Library.collections_offline_store import CollectionsOfflineStore
from tldw_chatbook.Sync_Interop import reading_control
from tldw_chatbook.Sync_Interop.reading_content_contract import FEATURE as CONTENT
from tldw_chatbook.Sync_Interop.reading_contract import FEATURE
from tldw_chatbook.Sync_Interop.reading_control import (
    ReadingSyncControl,
    ReadingUnavailable,
    reading_run_lock,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture
def library(tmp_path, monkeypatch):
    lib = enrolled_library(tmp_path, monkeypatch)
    app = lib.app
    app.media_db = lib.db("media")
    db = LibraryCollectionsDB(tmp_path / "reading.db")
    repo = app.collections_capture_repository = CollectionsCaptureRepository(
        db, authority_key="local:desktop"
    )
    app.collections_offline_store = CollectionsOfflineStore(
        repo, data_root=tmp_path, authority_fingerprint="a" * 64
    )

    def enroll():
        c = lib.control
        parent = c.capture()
        selected = dict(
            source=parent.source,
            user="owner",
            dataset="library",
            owner_epoch=str(uuid4()),
            enrollment=parent.enrollment,
            device=parent.device,
            revision=parent.revision,
        )
        owner = c._bookmark_owner(parent, selected, lambda: None)
        owner.bind()
        assert app.sync_state_repository.select_reading_bookmarks(
            **parent.scope,
            device_id=parent.device,
            dataset_id=parent.enrollment,
            enrollment_revision=parent.revision,
            selection=selected,
            authorize=lambda: None,
        )
        return c._content_owner(c.capture(), owner)

    lib.enroll = enroll
    try:
        yield lib
    finally:
        db.close()


def toggle(control):
    control.configure_automatic_reading(control.capture_automatic_reading())


async def test_approval_is_separate_durable_and_revocable_offline(library, monkeypatch):
    c, app = library.control, library.app
    with pytest.raises(ReadingUnavailable, match="bookmarks"):
        c.capture_automatic_reading()
    library.enroll()
    with monkeypatch.context() as patch:
        patch.setattr(
            app.server_context_provider,
            "get_active_context",
            lambda: pytest.fail("credential lookup"),
        )
        assert await c.poll_automatic_reading() is None
    toggle(c)
    assert len(library.read()["automatic_reading"]) == 64
    assert not library.attempts
    restarted = app.reading_bookmark_sync = ReadingSyncControl(app)
    result = await restarted.poll_automatic_reading()
    assert "retry" in result and "private" not in result
    library.runtime.server_reachability = "unreachable"
    assert await restarted.poll_automatic_reading() is None
    toggle(restarted)
    assert "automatic_reading" not in library.read()
    with pytest.raises(ReadingUnavailable):
        toggle(restarted)
    library.runtime.server_reachability = "reachable"
    assert restarted.capture().selected
    assert await restarted.poll_automatic_reading() is None
    assert library.attempts == [FEATURE]


async def test_scope_expansion_and_stale_confirmation_do_not_authorize_content(library):
    c = library.control
    native = library.enroll()
    original = c.capture_automatic_reading()
    assert not original.content
    toggle(c)
    native.enable()
    assert await c.poll_automatic_reading() is None
    assert not c.capture_automatic_reading().active
    toggle(c)
    with pytest.raises(ReadingUnavailable):
        c.configure_automatic_reading(original)
    assert c.capture_automatic_reading().content
    toggle(c)
    assert not library.attempts
    await c.poll_automatic_reading()
    assert library.attempts == [CONTENT]


async def test_pauses_on_replacement_or_wrong_source_and_recovers(library, monkeypatch):
    c, app = library.control, library.app
    library.enroll().enable()
    toggle(c)
    for obj, attr, replacement in (
        (library.runtime, "active_source", "local"),
        (library.context, "auth_token", "different"),
        (app, "media_db", library.db("replacement")),
        (app, "collections_offline_store", None),
        (
            app.collections_offline_store,
            "authority_root",
            app.collections_offline_store.authority_root.parent,
        ),
        (app, "collections_capture_repository", None),
        (
            app.workspace_registry_service,
            "get_active_workspace",
            lambda: SimpleNamespace(workspace_id="other"),
        ),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, attr, replacement)
            assert await c.poll_automatic_reading() is None
    with reading_run_lock(app.collections_capture_repository.db.db_path):
        await c.poll_automatic_reading()
    assert not library.attempts
    await c.poll_automatic_reading()
    assert library.attempts == [CONTENT]


async def test_overlapping_tick_and_stop_while_waiting_for_library_lock(
    library, monkeypatch
):
    c = library.control
    library.enroll()
    toggle(c)
    started, resume = threading.Event(), threading.Event()

    @contextmanager
    def blocked(*args, **kwargs):
        started.set()
        assert resume.wait(15)
        with reading_run_lock(*args, **kwargs):
            yield

    monkeypatch.setattr(reading_control, "reading_run_lock", blocked)
    running = asyncio.create_task(c.poll_automatic_reading())
    try:
        assert await asyncio.to_thread(started.wait, 15)
        assert await asyncio.wait_for(c.poll_automatic_reading(), 2) is None
        toggle(c)
    finally:
        resume.set()
    await running
    assert not library.attempts
    assert c.last_automatic_reading is None


async def test_settings_explains_the_current_selection_and_requires_confirmation(
    library,
):
    from tldw_chatbook.UI.Settings_Modules.reading_sync import (
        open_reading_dialog,
        run_reading_action,
    )

    owner = library.enroll()
    dialogs, requests, notices = [], [], []
    screen = SimpleNamespace(
        app_instance=library.app,
        app=SimpleNamespace(
            push_screen=dialogs.append,
            notify=lambda text, **kwargs: notices.append(text),
        ),
        is_mounted=True,
        _run_reading_bookmarks=requests.append,
    )
    await open_reading_dialog(screen, "automatic-reading")
    assert dialogs, notices
    dialog = dialogs.pop()
    assert "bookmarks only" in dialog.message and dialog.confirm_label == "Start"
    for field in ("URLs", "summaries", "bookmark notes", "dates"):
        assert field in dialog.message
    assert not requests and "automatic_reading" not in library.read()
    owner.enable()
    await open_reading_dialog(screen, "automatic-reading")
    dialog = dialogs.pop()
    for term in ("annotations", "saved searches", "kept", "Notes", "Media"):
        assert term in dialog.message
    await dialog.confirm_callback()
    await run_reading_action(screen, requests.pop())
    assert "automatic_reading" in library.read(), notices
    await open_reading_dialog(screen, "automatic-reading")
    stop = dialogs.pop()
    assert stop.confirm_label == "Stop"
    await stop.confirm_callback()
    await run_reading_action(screen, requests.pop())
    assert "automatic_reading" not in library.read()
    assert not library.attempts


async def test_recovery_blocks_new_polls_and_waits_for_cancelled_workers(
    library, monkeypatch
):
    import time

    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import ProducerLifetime

    c = library.control
    library.enroll().enable()
    toggle(c)
    lifetime = ProducerLifetime()
    library.app.manual_sync_control_service._producer_lifetime = lifetime
    started, resume = threading.Event(), threading.Event()

    async def delayed(*args, **kwargs):
        started.set()
        assert resume.wait(15)
        raise OSError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(reading_control, "remote_target", delayed)
        worker = asyncio.create_task(c.poll_automatic_reading())
        try:
            assert await asyncio.to_thread(started.wait, 15)
            lifetime.close()
            worker.cancel()
            with pytest.raises(asyncio.CancelledError):
                await worker
            assert not await lifetime.drain(time.monotonic() + 0.05)
        finally:
            resume.set()
        assert await lifetime.drain(time.monotonic() + 15)
    with pytest.raises(RecoveryRequired):
        await c.poll_automatic_reading()
    lifetime.resume()
    await c.poll_automatic_reading()
    assert library.attempts == [CONTENT]
