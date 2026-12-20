"""Device consent and worker boundaries for the native Prompt Library."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Sync_Interop.automatic_library import enrolled_library
from tldw_chatbook.Backup_Recovery import activation
from tldw_chatbook.DB.Prompts_DB import PromptsDatabase
from tldw_chatbook.Prompt_Management.prompt_sync import PromptSync
from tldw_chatbook.Sync_Interop.personal_collection_control import _selection_key
from tldw_chatbook.Sync_Interop.prompt_contract import FEATURE
from tldw_chatbook.Sync_Interop.reading_control import (
    ReadingSyncControl,
    ReadingUnavailable,
    reading_run_lock,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture
def library(tmp_path, monkeypatch):
    lib = enrolled_library(tmp_path, monkeypatch)
    db = lib.app.prompts_db = PromptsDatabase(tmp_path / "prompts.db", client_id="test")
    c = lib.control
    action = c.capture_prompts().enrollment
    selection = dict(
        source=action.source,
        user="owner",
        dataset="library",
        owner_epoch=str(uuid4()),
        enrollment=action.enrollment,
        device=action.device,
        revision=action.revision,
    )
    lib.owner = PromptSync(
        db,
        c.home_binding(action, selection),
        _selection_key(selection, FEATURE),
        lambda: None,
    )

    def enroll():
        assert lib.app.sync_state_repository.select_library_product(
            feature=FEATURE,
            **action.scope,
            device_id=action.device,
            dataset_id=action.enrollment,
            enrollment_revision=action.revision,
            selection=selection,
            authorize=lambda: None,
        )

    lib.enroll = enroll
    try:
        yield lib
    finally:
        db.close_connection()


def toggle(c):
    return c.configure_automatic_prompts(c.capture_automatic_prompts())


async def test_needs_both_enrollments_offline_stop_keeps_manual_selection(library):
    c = library.control
    with pytest.raises(ReadingUnavailable, match="prompts and recipes"):
        toggle(c)
    library.enroll()
    with pytest.raises(ReadingUnavailable):
        toggle(c)
    library.owner.select()
    assert await c.poll_automatic_prompts() is None
    stale = c.capture_automatic_prompts()
    toggle(c)
    with pytest.raises(ReadingUnavailable):
        c.configure_automatic_prompts(stale)
    assert len(library.read()["automatic_prompts"]) == 64
    assert not library.attempts
    c = library.app.reading_bookmark_sync = ReadingSyncControl(library.app)
    result = await c.poll_automatic_prompts()
    assert "retry" in result and "private" not in result
    library.runtime.server_reachability = "unreachable"
    assert await c.poll_automatic_prompts() is None
    toggle(c)
    with pytest.raises(ReadingUnavailable):
        toggle(c)
    library.runtime.server_reachability = "reachable"
    assert c.capture_prompts().selected and library.owner.selected()
    assert "automatic_prompts" not in library.read()
    assert await c.poll_automatic_prompts() is None
    assert library.attempts == [FEATURE]


async def test_pauses_for_lock_recovery_credential_or_replaced_store(
    library, monkeypatch, tmp_path
):
    c, app = library.control, library.app
    library.enroll()
    library.owner.select()
    toggle(c)
    with reading_run_lock(tmp_path / "prompts.db", prompts=True):
        await c.poll_automatic_prompts()
    for obj, attr, replacement in (
        (library.context, "auth_token", "different"),
        (library.runtime, "active_source", "local"),
        (activation, "replacement_data_identity", lambda: "restored"),
        (app, "prompts_db", library.db("different")),
        (
            app.workspace_registry_service,
            "get_active_workspace",
            lambda: SimpleNamespace(workspace_id="other"),
        ),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, attr, replacement)
            assert await c.poll_automatic_prompts() is None
    assert not library.attempts
    db = app.prompts_db

    def worker():
        from tldw_chatbook.Sync_Interop.automatic_reading import poll

        poll(c, product="prompts")
        assert getattr(db._local, "conn", None) is None

    await asyncio.to_thread(worker)
    assert library.attempts == [FEATURE]
    with db.transaction() as conn:
        conn.execute("DELETE FROM prompt_sync_selections")
    assert await c.poll_automatic_prompts() is None
    assert library.attempts == [FEATURE]


async def test_settings_confirm_and_last_result_without_collections(library):
    from tldw_chatbook.UI.Settings_Modules.reading_sync import (
        open_reading_dialog,
        run_reading_action,
    )

    library.enroll()
    library.owner.select()
    dialogs, requests, notices = [], [], []
    screen = SimpleNamespace(
        app_instance=library.app,
        is_mounted=True,
        _run_reading_bookmarks=requests.append,
        app=SimpleNamespace(
            push_screen=dialogs.append,
            notify=lambda text, **kwargs: notices.append(text),
        ),
    )
    await open_reading_dialog(screen, "automatic-prompts")
    assert dialogs, notices
    dialog = dialogs.pop()
    assert dialog.confirm_label == "Start"
    for label in ("system", "user", "definitions", "keywords", "Trash", "every minute"):
        assert label in dialog.message
    assert not requests and "automatic_prompts" not in library.read()
    await dialog.confirm_callback()
    await run_reading_action(screen, requests.pop())
    result = await library.control.poll_automatic_prompts()
    await open_reading_dialog(screen, "automatic-prompts")
    stop = dialogs.pop()
    assert result in stop.message and stop.confirm_label == "Stop"
    await stop.confirm_callback()
    await run_reading_action(screen, requests.pop())
    assert library.control.last_automatic_prompts is None
    assert "automatic_prompts" not in library.read()
