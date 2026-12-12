"""Recurring database Notes consent, isolation and native dispatch."""

import asyncio
from types import SimpleNamespace

import pytest

from Tests.Sync_Interop.test_manual_database_notes_control import (
    SCOPE,
    controls as controls,
    enroll,
)
from tldw_chatbook.Sync_Interop.manual_sync_control import ManualSyncControlService
from tldw_chatbook.Sync_Interop.notes_first_link import NotesFirstLinkResult

pytestmark = pytest.mark.asyncio
TARGET = (bytes(range(32)),)


@pytest.fixture
def selected(controls):
    control, owner = controls
    control.notes_scope_getter = lambda: dict(SCOPE)
    owner.target = TARGET
    owner.enabled = True
    enroll(control.state_repository, manual_database_notes={"domain": "notes.note"})
    return control, owner


async def configure(control, enabled=True):
    return await control.configure_automatic_notes(
        **SCOPE, enabled=enabled, expected_notes_target=TARGET
    )


async def test_only_explicit_consent_runs_and_restart_keeps_exact_scope(selected):
    control, owner = selected
    before = control.preview(**SCOPE)
    assert before.notes_enabled and not before.automatic_notes_target
    assert await control.poll_automatic_notes() is None
    after = await configure(control)
    assert after.automatic_notes_target == TARGET
    assert after.profile_target == before.profile_target
    assert after.profile["dataset_cursors"] == before.profile["dataset_cursors"]
    owner.pending = 0
    owner.outcomes = [NotesFirstLinkResult("complete", complete=True)]
    restarted = ManualSyncControlService(
        state_repository=control.state_repository,
        local_first_sync_service=control.local_first_sync_service,
        notes_scope_getter=control.notes_scope_getter,
        notes_database_getter=control.notes_database_getter,
    )
    assert (await restarted.poll_automatic_notes()).status == "success"
    assert not owner.outcomes
    assert "completed" in restarted.preview(**SCOPE).automatic_notes_result
    assert not (await configure(restarted, False)).automatic_notes_target
    assert await restarted.poll_automatic_notes() is None
    assert restarted.preview(**SCOPE).notes_enabled
    owner.outcomes = [NotesFirstLinkResult("complete", complete=True)]
    assert (
        await restarted.run_once(**SCOPE, require_database_notes=True)
    ).status == "success"
    restarted.local_first_sync_service.sync_once.assert_not_called()


async def test_wrong_scope_replaced_owner_and_stale_confirmation_are_fenced(selected):
    control, owner = selected
    owner.target = (bytes(32),)
    with pytest.raises(ValueError):
        await configure(control)
    owner.target = TARGET
    await configure(control)
    owner.outcomes = [NotesFirstLinkResult("complete", complete=True)]
    for scope in (
        None,
        dict(SCOPE, workspace_scope="other"),
        dict(SCOPE, authenticated_principal_id="other"),
    ):
        control.notes_scope_getter = lambda scope=scope: scope
        assert await control.poll_automatic_notes() is None
    control.notes_scope_getter = lambda: dict(SCOPE)
    owner.target = (bytes(32),)
    assert await control.poll_automatic_notes() is None
    assert len(owner.outcomes) == 1
    owner.enabled = False
    owner.reason = "storage_changed"
    assert not (await configure(control, False)).automatic_notes_target
    assert await control.poll_automatic_notes() is None


async def test_transient_failure_recovers_and_conflict_is_left_for_review(selected):
    control, owner = selected
    await configure(control)
    owner.outcomes = [
        RuntimeError("private body"),
        NotesFirstLinkResult("capture", reason="server_notes_require_review"),
        NotesFirstLinkResult("complete", complete=True),
    ]
    result = await control.poll_automatic_notes()
    assert result.status == "blocked"
    assert "private body" not in control.preview(**SCOPE).automatic_notes_result
    result = await control.poll_automatic_notes()
    assert result.status == "conflict"
    assert "review" in control.preview(**SCOPE).automatic_notes_result.lower()
    assert (await control.poll_automatic_notes()).status == "success"
    assert not owner.outcomes


@pytest.mark.parametrize("manual", [True, False])
async def test_busy_notes_pass_skips_ticks_and_stop_prevents_next_pass(
    selected, manual
):
    control, owner = selected
    await configure(control)
    running, resume = asyncio.Event(), asyncio.Event()

    async def run(*args, **kwargs):
        assert not running.is_set()
        running.set()
        await resume.wait()
        return NotesFirstLinkResult("complete", complete=True)

    owner.run_manual_database_notes = run
    first = asyncio.create_task(
        control.run_once(**SCOPE, require_database_notes=True)
        if manual
        else control.poll_automatic_notes()
    )
    try:
        await asyncio.wait_for(running.wait(), 4)
        assert await control.poll_automatic_notes() is None
        await configure(control, False)
    finally:
        resume.set()
        await first
    assert await control.poll_automatic_notes() is None


async def test_deferred_worker_survives_offline_deletion_check_and_does_not_overlap(
    selected,
):
    from tldw_chatbook.app_manual_sync import poll_enrolled_notes_deletions

    control, owner = selected
    await configure(control)
    owner.outcomes = [NotesFirstLinkResult("complete", complete=True)]
    jobs = []

    async def offline(db):
        raise OSError("temporary failure")

    app = SimpleNamespace(
        server_sync_service=SimpleNamespace(reconcile_library_note_purges=offline),
        manual_sync_control_service=control,
        chachanotes_db=owner.db,
        screen_stack=[],
        run_worker=lambda job, **kw: jobs.append(job),
    )
    poll_enrolled_notes_deletions(app)
    poll_enrolled_notes_deletions(app)
    assert len(jobs) == 1
    await jobs.pop()
    assert not owner.outcomes
    assert not app._notes_deletion_poll_active


async def test_unselected_device_never_probes_credentials_or_creates_sync_state(
    tmp_path, selected
):
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    control, _ = selected
    control.notes_scope_getter = lambda: pytest.fail(
        "looked up a credential without approval"
    )
    assert await control.poll_automatic_notes() is None
    unused = tmp_path / "absent.sqlite"
    control.state_repository = SyncStateRepository(unused)
    assert await control.poll_automatic_notes() is None
    assert not unused.exists()


async def test_revoking_while_an_automatic_preview_is_running_fences_dispatch(
    selected, monkeypatch
):
    import threading

    control, owner = selected
    await configure(control)
    owner.outcomes = [NotesFirstLinkResult("complete", complete=True)]
    preview = control.preview
    read, resume = threading.Event(), threading.Event()

    def intercept(**kwargs):
        result = preview(**kwargs)
        if not read.is_set():
            read.set()
            assert resume.wait(5)
        return result

    monkeypatch.setattr(control, "preview", intercept)
    task = asyncio.create_task(control.poll_automatic_notes())
    try:
        assert await asyncio.to_thread(read.wait, 4)
        await configure(control, False)
    finally:
        resume.set()
    assert await task is None
    assert len(owner.outcomes) == 1


async def test_maintenance_blocks_a_new_tick_and_leaves_consent_ready_to_resume(
    selected,
):
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

    control, owner = selected
    await configure(control)
    owner.outcomes = [NotesFirstLinkResult("complete", complete=True)]
    control._maintenance_close_admission()
    with pytest.raises(RecoveryRequired):
        await control.poll_automatic_notes()
    assert len(owner.outcomes) == 1
    control._maintenance_resume()
    assert (await control.poll_automatic_notes()).status == "success"


async def test_reenrollment_does_not_inherit_or_accept_the_previous_grant(selected):
    control, owner = selected
    repo = control.state_repository
    previous = (await configure(control)).profile
    enroll(repo, manual_database_notes={"domain": "notes.note", "revision": "new"})
    assert not repo.set_automatic_product(
        previous, product="database_notes", target=TARGET[0].hex(), enabled=True
    )
    assert not control.preview(**SCOPE).automatic_notes_target
    assert await control.poll_automatic_notes() is None
    assert not owner.outcomes
