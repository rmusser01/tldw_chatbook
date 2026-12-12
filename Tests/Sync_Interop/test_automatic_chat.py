"""Consent, scope changes and scheduling of enrolled personal Chat."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from Tests.Sync_Interop.test_manual_database_notes_control import (
    SCOPE,
    controls as controls,
    enroll,
)
from tldw_chatbook.Sync_Interop import manual_chat
from tldw_chatbook.UI.Settings_Modules.manual_sync import product_rows

pytestmark = pytest.mark.asyncio
TARGET = (bytes(range(32)),)
OTHER = (bytes(reversed(range(32))),)
SUCCESS = dict(complete=True, sent=1, received=2, reason=None)


@pytest.fixture
def selected(controls, monkeypatch):
    control, owner = controls
    control.notes_scope_getter = lambda: dict(SCOPE)
    owner.enabled = True
    owner.target = OTHER
    selection = {"domains": list(manual_chat.DOMAINS), "source_identity": [1, 2]}
    enroll(
        control.state_repository,
        manual_database_notes={"domain": "notes.note"},
        manual_chat=selection,
    )
    state = dict(chat_enabled=True, chat_target=TARGET)

    def preview(service, db, scope):
        assert service is owner and db is owner.db and scope == SCOPE
        return dict(state)

    monkeypatch.setattr(manual_chat, "preview", preview)
    run = AsyncMock(return_value=SUCCESS)
    monkeypatch.setattr(manual_chat, "run", run)
    return control, state, run


async def configure(control, enabled=True, target=TARGET):
    return await control.configure_automatic_chat(
        **SCOPE, enabled=enabled, expected_chat_target=target
    )


async def test_consent_is_independent_persistent_and_manual_still_works(selected):
    control, _, run = selected
    before = control.preview(**SCOPE)
    assert dict(product_rows(before))["Automatic Chat sync"] == "Off"
    assert await control.poll_automatic_chat() is None
    await control.configure_automatic_notes(
        **SCOPE, enabled=True, expected_notes_target=OTHER
    )
    assert await control.poll_automatic_chat() is None
    active = await configure(control)
    assert active.automatic_chat_target == TARGET
    assert active.automatic_notes_target == OTHER
    assert before.profile["updated_at"] == active.profile["updated_at"]
    run.assert_not_called()
    assert "up to date" in await control.poll_automatic_chat()
    rows = dict(product_rows(control.preview(**SCOPE)))
    assert rows["Automatic Chat sync"] == "On"
    assert "Sent 1. Received 2." in rows["Last automatic Chat run"]
    stopped = await configure(control, False)
    assert stopped.chat_enabled and stopped.automatic_notes_target == OTHER
    assert not stopped.automatic_chat_target
    assert await control.poll_automatic_chat() is None
    assert (
        await control.run_chat(**SCOPE, expected_chat_target=TARGET)
    ).status == "success"
    assert run.await_count == 2


async def test_no_approval_does_not_consult_credentials_or_open_unused_store(
    selected, tmp_path
):
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    control, _, run = selected
    control.notes_scope_getter = lambda: pytest.fail("credential lookup")
    assert await control.poll_automatic_chat() is None
    unused = tmp_path / "unused.sqlite"
    control.state_repository = SyncStateRepository(unused)
    assert await control.poll_automatic_chat() is None
    assert not unused.exists()
    run.assert_not_called()


async def test_changed_target_account_and_blocked_owner_prevent_transfers(selected):
    control, state, run = selected
    with pytest.raises(ValueError):
        await configure(control, target=OTHER)
    await configure(control)
    for scope in (
        None,
        dict(SCOPE, workspace_scope="elsewhere"),
        dict(SCOPE, authenticated_principal_id="other"),
    ):
        control.notes_scope_getter = lambda scope=scope: scope
        assert await control.poll_automatic_chat() is None
    control.notes_scope_getter = lambda: dict(SCOPE)
    state["chat_target"] = OTHER
    assert await control.poll_automatic_chat() is None
    state.clear()
    state["chat_reason"] = "storage_changed"
    assert await control.poll_automatic_chat() is None
    assert (
        dict(product_rows(control.preview(**SCOPE)))["Automatic Chat sync"] == "Paused"
    )
    assert not (await configure(control, False)).automatic_chat_target
    run.assert_not_called()


async def test_attachment_upgrade_cannot_reuse_or_restore_prior_consent(selected):
    control, state, run = selected
    repo = control.state_repository
    previous = control.preview(**SCOPE).profile
    await configure(control)
    old = previous["dry_run_metadata"]["manual_chat"]
    assert repo.select_manual_product(
        **SCOPE,
        product="manual_chat",
        device_id=previous["device_id"],
        dataset_id=previous["dataset_id"],
        enrollment_revision=previous["updated_at"],
        selection=dict(old, attachments=True),
        previous_selection=old,
        authorize=lambda: None,
    )
    state.update(chat_target=OTHER, chat_attachments_enabled=True)
    assert await control.poll_automatic_chat() is None
    assert not control.preview(**SCOPE).automatic_chat_target
    assert not repo.set_automatic_product(
        previous, product="chat", target=TARGET[0].hex(), enabled=True
    )
    with pytest.raises(ValueError):
        await configure(control)
    run.assert_not_called()
    await configure(control, target=OTHER)
    assert "up to date" in await control.poll_automatic_chat()
    assert run.await_args.args[3] == OTHER


async def test_stop_during_preview_prevents_dispatch(selected, monkeypatch):
    control, _, run = selected
    await configure(control)
    preview = manual_chat.preview
    read, resume = threading.Event(), threading.Event()

    def intercept(*args):
        result = preview(*args)
        if not read.is_set():
            read.set()
            assert resume.wait(10)
        return result

    monkeypatch.setattr(manual_chat, "preview", intercept)
    task = asyncio.create_task(control.poll_automatic_chat())
    try:
        assert await asyncio.to_thread(read.wait, 5)
        await configure(control, False)
    finally:
        resume.set()
    assert await task is None
    run.assert_not_called()


@pytest.mark.parametrize("manual", [True, False])
async def test_busy_chat_skips_ticks_and_stop_blocks_later_runs(selected, manual):
    control, _, run = selected
    await configure(control)
    started, finish = asyncio.Event(), asyncio.Event()

    async def busy(*args):
        started.set()
        await finish.wait()
        return SUCCESS

    run.side_effect = busy
    task = asyncio.create_task(
        control.run_chat(**SCOPE, expected_chat_target=TARGET)
        if manual
        else control.poll_automatic_chat()
    )
    try:
        await asyncio.wait_for(started.wait(), 5)
        assert await control.poll_automatic_chat() is None
        await configure(control, False)
    finally:
        finish.set()
        await task
    assert await control.poll_automatic_chat() is None
    run.assert_awaited_once()


async def test_transient_failure_undo_and_review_retry_without_notes_preview(
    selected, monkeypatch
):
    control, _, run = selected
    await configure(control)
    monkeypatch.setattr(
        control.local_first_sync_service.server_service,
        "preview_manual_database_notes",
        lambda *_a, **_kw: pytest.fail("read unrelated Notes"),
    )
    run.side_effect = [
        dict(SUCCESS, reason=reason, complete=False)
        for reason in (
            "server_unavailable",
            "chat_undo_open",
            "chat_identity_collision",
            None,
        )
    ] + [SUCCESS]
    for expected in (
        "could not be reached",
        "Undo",
        "review",
        "automatically",
        "up to date",
    ):
        result = await control.poll_automatic_chat()
        assert expected in result
    assert await control.poll_automatic_notes() is None


async def test_app_tick_survives_notes_failure_and_maintenance(selected, monkeypatch):
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.app_manual_sync import poll_enrolled_notes_deletions

    control, _, run = selected
    await configure(control)
    control._maintenance_close_admission()
    with pytest.raises(RecoveryRequired):
        await control.poll_automatic_chat()
    control._maintenance_resume()
    monkeypatch.setattr(
        control, "poll_automatic_notes", AsyncMock(side_effect=OSError())
    )
    jobs = []
    app = SimpleNamespace(
        server_sync_service=SimpleNamespace(
            reconcile_library_note_purges=AsyncMock(side_effect=OSError())
        ),
        chachanotes_db=object(),
        manual_sync_control_service=control,
        screen_stack=[],
        run_worker=lambda job, **kwargs: jobs.append(job),
    )
    poll_enrolled_notes_deletions(app)
    poll_enrolled_notes_deletions(app)
    assert len(jobs) == 1
    await jobs.pop()
    assert not app._notes_deletion_poll_active
    run.assert_awaited_once()
