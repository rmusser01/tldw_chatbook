"""Current-dev export and maintenance owners retain structured source authority."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from Tests.Library.test_library_file_export import _answer, _FakeApp, _prompt_worker_screen
from Tests.Notes.test_notes_sync_runtime import _Adapter, _owner
from tldw_chatbook.Notes.notes_device_state_store import NotesDeviceStateStore


@pytest.mark.asyncio
@pytest.mark.parametrize("export_format", ["source", "portable"])
@pytest.mark.parametrize("source", ["\ufeffa\r\nb\r", "a\n", "a"])
async def test_source_export_preserves_bytes_and_refused_replacement(
    tmp_path, monkeypatch, source, export_format
):
    from tldw_chatbook.UI.Library_Modules import library_file_export as seam
    from tldw_chatbook.Utils import atomic_file_ops

    native_fdopen = atomic_file_ops.os.fdopen

    def windows_newline_default(fd, mode, **kwargs):
        if mode == "w" and kwargs.get("newline") is None:
            kwargs["newline"] = "\r\n"
        return native_fdopen(fd, mode, **kwargs)

    monkeypatch.setattr(atomic_file_ops.os, "fdopen", windows_newline_default)
    app = _FakeApp()
    finished = []
    async with _prompt_worker_screen(app) as screen:
        screen.app_instance = SimpleNamespace(notify=app.notify)
        screen._finish_library_notes_operation = lambda op, **kw: finished.append(kw)
        screen._notes_controller = SimpleNamespace(_cancel_library_notes_operation=lambda op: None)
        target = tmp_path / "source.yaml"
        seam.export_library_note_file(
            screen,
            target,
            export_format,
            "Title",
            source,
            "",
            "note",
            "operation",
            content_language="yaml",
        )
        from tldw_chatbook.Library.library_notes_state import build_note_export_content

        expected = build_note_export_content(
            "Title", source, "", "note", export_format, content_language="yaml"
        )
        await screen.workers.wait_for_complete()
        assert target.read_bytes() == expected.encode("utf-8")
        target.write_bytes(b"keep existing")
        seam.export_library_note_file(
            screen,
            target,
            export_format,
            "Title",
            source,
            "",
            "note",
            "operation",
            content_language="yaml",
        )
        await screen.workers.wait_for_complete()
        assert target.read_bytes() == b"keep existing"
        await _answer(app, False)
        assert target.read_bytes() == b"keep existing"


@pytest.mark.asyncio
async def test_recovery_producer_drain_waits_for_accepted_write_and_fences_new_calls(
    tmp_path,
):
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

    store = NotesDeviceStateStore(tmp_path / "device.db")
    owner, _, _ = _owner(store=store, admitted=False, adapter=_Adapter([]))
    started, release = threading.Event(), threading.Event()

    def pending_write():
        started.set()
        assert release.wait(3)
        return "saved"

    task = asyncio.create_task(owner._run_draft_recovery(pending_write))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        owner._maintenance_close_admission()
        assert not await owner._producer_lifetime.drain(time.monotonic() + 0.03)
        with pytest.raises(RecoveryRequired, match="runtime_producer_paused"):
            await owner._run_draft_recovery(lambda: None)
    finally:
        release.set()
        assert await task == "saved"
        await owner.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("retirement", ["shutdown", "backup"])
async def test_double_cancelled_real_draft_write_stays_owned_until_completion(
    tmp_path, retirement
):
    from tldw_chatbook.Library.library_notes_state import DatabaseNoteDraft
    from tldw_chatbook.Notes.note_draft_recovery import NoteDraftScope

    path = tmp_path / "held-draft.db"
    store = NotesDeviceStateStore(path)
    adapter = _Adapter([])
    close_requested = threading.Event()
    adapter.close = close_requested.set
    owner, _, _ = _owner(store=store, admitted=False, adapter=adapter)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    scope = NoteDraftScope("profile", "alice", None)
    source = "\ufeffkey: 9007199254740993\r\n"
    draft = DatabaseNoteDraft("held", "Held", source, "", 1, "yaml")

    def held_write():
        try:
            with store.transaction(immediate=True) as connection:
                connection.execute(
                    "INSERT INTO note_drafts VALUES(?,?,?,?,?,?,?,?)",
                    (
                        scope.key(),
                        draft.note_id,
                        draft.title,
                        draft.body,
                        draft.keywords_text,
                        draft.content_language,
                        draft.revision,
                        1,
                    ),
                )
                entered.set()
                assert release.wait(5), "test did not release the native write"
        finally:
            finished.set()

    task = asyncio.create_task(owner._run_draft_recovery(held_write))
    settling = None
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel("first cancellation")
        await asyncio.sleep(0)
        task.cancel("second cancellation")
        await asyncio.sleep(0)
        assert not finished.is_set()
        if retirement == "shutdown":
            settling = asyncio.create_task(owner.shutdown())
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(settling), 0.05)
            assert not close_requested.is_set(), (
                "adapter retired before native write returned"
            )
        else:
            owner._maintenance_close_admission()
            assert not await owner._maintenance_drain(time.monotonic() + 0.05)
            assert owner._maintenance_quiesce_task is None, (
                "backup quiesced before native write returned"
            )
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        if settling is not None:
            await settling
        if retirement == "backup":
            assert await owner._maintenance_drain(time.monotonic() + 2)
            owner._maintenance_resume()
        await owner.shutdown()
    assert finished.is_set()
    reopened = NotesDeviceStateStore(path)
    try:
        with reopened.transaction() as connection:
            assert tuple(
                connection.execute(
                    "SELECT body,content_language FROM note_drafts WHERE note_id='held'"
                ).fetchone()
            ) == (source, "yaml")
    finally:
        reopened.close()
