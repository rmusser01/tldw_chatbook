from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_chatbook.Sync_Interop.manual_sync_control import ManualSyncControlService
from tldw_chatbook.Sync_Interop.notes_first_link import NotesFirstLinkResult
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.Sync_Interop.sync_state import NOTES_ORGANIZATION_DOMAINS


SCOPE = dict(
    server_profile_id="home",
    authenticated_principal_id="principal-a",
    workspace_scope="workspace-default",
)


def enroll(repo, *, scope=SCOPE, organization=False, **metadata):
    domains = ["notes.note", "chat.conversation", "chat.message"]
    if organization:
        domains.extend(NOTES_ORGANIZATION_DOMAINS)
    repo.set_sync_v2_profile_state(
        **scope,
        profile_mode="local_first_sync",
        dataset_id="approved-dataset",
        device_id="approved-device",
        capabilities={
            "domains": domains,
            "supported_adapter_versions": {domain: [1] for domain in domains},
        },
        dry_run_metadata={
            "enrollment_only": True,
            "encryption_policy": "server_trusted_v1",
            "domains": domains,
            **metadata,
        },
    )


class NativeOwner:
    """Stand in for the separately qualified scoped Notes transport."""

    def __init__(self, db):
        self.db = db
        self.target = ("private source generation",)
        self.enabled = False
        self.reason = None
        self.pending = 2
        self.outcomes = []

    def preview_manual_database_notes(self, db, **scope):
        assert db is self.db and scope == SCOPE
        return {
            "enabled": self.enabled,
            "can_enable": not self.enabled and self.reason is None,
            "pending_count": self.pending,
            "local_count": 5,
            "trashed_count": 1,
            "reason": self.reason,
            "target": self.target,
        }

    async def enable_manual_database_notes(self, db, *, expected_target=None, **scope):
        assert expected_target == self.target
        self.enabled = True
        return self.preview_manual_database_notes(db, **scope)

    async def run_manual_database_notes(self, db, *, expected_target=None, **scope):
        assert db is self.db and scope == SCOPE and self.enabled
        assert expected_target == self.target
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if outcome.complete:
            self.pending = 0
        return outcome


@pytest.fixture
def controls(tmp_path, monkeypatch):
    with closing(SyncStateRepository(tmp_path / "sync.db")) as repo:
        enroll(repo)
        db = object()
        owner = NativeOwner(db)
        runner = SimpleNamespace(
            server_service=owner,
            sync_once=AsyncMock(side_effect=AssertionError("legacy runner was used")),
            local_store=object(),
        )
        service = ManualSyncControlService(
            state_repository=repo,
            local_first_sync_service=runner,
            dataset_keys={"approved-dataset": bytes(32)},
        )
        service.notes_database_getter = lambda: db
        monkeypatch.setattr(
            repo,
            "list_pending_sync_v2_outbox_envelopes",
            lambda **_: pytest.fail("native preview opened generic envelope bodies"),
        )
        yield service, owner


def test_metadata_only_home_reports_media_file_upgrade_without_blocking_notes(controls, monkeypatch):
    control, _ = controls
    profile = control.state_repository.get_sync_v2_profile_state(**SCOPE)
    profile["capabilities"]["domains"].append("media.item")
    monkeypatch.setattr(control.state_repository, "get_sync_v2_profile_state", lambda **scope: profile)
    control.media_database_getter = lambda: pytest.fail("metadata-only home opened the Media library")

    preview = control.preview(**SCOPE)
    assert preview.can_enable_notes
    assert not preview.can_enable_media
    assert preview.media_reason == "server_upgrade_required"


@pytest.mark.asyncio
async def test_preview_enable_and_resumable_run_use_only_native_database_notes(
    controls,
):
    control, owner = controls
    owner.outcomes = [
        NotesFirstLinkResult("publish", remote_cursor=3),
        NotesFirstLinkResult("complete", complete=True, remote_cursor=4),
    ]

    available = control.preview(**SCOPE)
    assert available.can_enable_notes and not available.can_run
    assert not available.notes_enabled
    assert available.pending_by_domain == {"notes.note": 2}
    assert (
        "5 local" in available.user_message and "1 in Trash" in available.user_message
    )
    assert "private source" not in repr(available)
    held = await control.run_once(**SCOPE, require_database_notes=True)
    assert held.status == "blocked"

    enabled = await control.enable_notes(
        **SCOPE, expected_notes_target=available.notes_target
    )
    assert enabled.notes_enabled and enabled.can_run and not enabled.can_enable_notes
    for expected in ("ready", "success"):
        result = await control.run_once(
            **SCOPE,
            expected_notes_target=enabled.notes_target,
            require_database_notes=True,
        )
        assert result.status == expected
        assert result.preview.notes_enabled and result.preview.can_run
        assert "private source" not in repr(result)
    assert result.preview.pending_total == 0
    assert result.summary["pending_count"] == 0
    assert not owner.outcomes
    control.local_first_sync_service.sync_once.assert_not_awaited()


@pytest.mark.parametrize("action", ["enable", "run"])
@pytest.mark.asyncio
async def test_confirmed_target_cannot_move_to_another_native_owner(controls, action):
    control, owner = controls
    owner.enabled = action == "run"
    offered = control.preview(**SCOPE)
    owner.target = ("different private source generation",)

    if action == "enable":
        result = await control.enable_notes(
            **SCOPE, expected_notes_target=offered.notes_target
        )
    else:
        result = await control.run_once(
            **SCOPE,
            expected_notes_target=offered.notes_target,
            require_database_notes=True,
        )

    assert result.status == "blocked"
    assert "changed" in result.user_message.lower()
    assert owner.enabled is (action == "run")


@pytest.mark.asyncio
async def test_native_confirmation_cannot_fall_back_to_legacy_profile(controls):
    control, _ = controls
    control.state_repository.set_sync_v2_profile_state(
        **SCOPE,
        profile_mode="local_first",
        device_id="approved-device",
        dataset_id="approved-dataset",
        dry_run_metadata={},
    )
    outcome = await control.run_once(**SCOPE, require_database_notes=True)
    assert outcome.status == "blocked"
    control.local_first_sync_service.sync_once.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_selection_rejects_a_different_requested_domain(controls):
    control, owner = controls
    owner.enabled = True
    assert not control.preview(**SCOPE, domains=["notes.note", "chat.message"]).can_run
    result = await control.run_once(**SCOPE, domains=["chat"])
    assert result.status == "blocked"
    assert result.summary["reason"] == "domain_ineligible"
    assert not owner.outcomes
    control.local_first_sync_service.sync_once.assert_not_awaited()


@pytest.mark.asyncio
async def test_permission_loss_before_run_keeps_the_precise_blocked_reason(controls):
    control, owner = controls
    owner.enabled = True
    target = control.preview(**SCOPE).notes_target
    owner.reason = "permission_denied"
    owner.target = None
    result = await control.run_once(**SCOPE, expected_notes_target=target)
    assert result.status == "blocked"
    assert result.summary["reason"] == "permission_denied"


@pytest.mark.asyncio
async def test_replaced_library_after_remote_return_never_reports_another_owner_as_done(
    controls, monkeypatch
):
    control, owner = controls
    owner.enabled = True

    async def switch_before_refresh(*args, **kwargs):
        owner.target = ("replacement generation",)
        return NotesFirstLinkResult("complete", complete=True)

    monkeypatch.setattr(owner, "run_manual_database_notes", switch_before_refresh)
    result = await control.run_once(**SCOPE, expected_notes_target=owner.target)
    assert result.status == "blocked"
    assert result.summary["reason"] == "storage_changed"


@pytest.mark.asyncio
async def test_native_run_shows_only_safe_reasons_and_counts(controls):
    control, owner = controls
    owner.enabled = True
    owner.outcomes = [
        NotesFirstLinkResult(
            "capture", reason="quota_exceeded", object_id="private title"
        ),
        RuntimeError("private title"),
        NotesFirstLinkResult(
            "private title", reason="private title", review_token="private title"
        ),
    ]
    for _ in range(3):
        result = await control.run_once(**SCOPE, expected_notes_target=owner.target)
        assert result.status == "blocked"
        assert "private title" not in repr(result)
        if len(owner.outcomes) == 2:
            assert "quota" in result.user_message.lower()
            assert result.summary["reason"] == "quota_exceeded"
        assert result.preview.pending_total == 2

    owner.reason = "device_revoked"
    disabled = control.preview(**SCOPE)
    assert not disabled.can_run and not disabled.can_enable_notes
    assert "revoked" in disabled.user_message.lower()


@pytest.mark.asyncio
async def test_native_run_leaves_independent_organization_setup_explicit(controls):
    control, owner = controls
    enroll(control.state_repository, organization=True)
    organization = SimpleNamespace(
        advance_enrollment=AsyncMock(return_value={"status": "ready"})
    )
    control.notes_organization_sync_service = SimpleNamespace(
        for_server_profile=lambda _: organization,
        notes_organization_ready=lambda **_: bool(
            organization.advance_enrollment.await_count
        ),
    )
    control.local_first_sync_service.pull_notes_organization_history = AsyncMock()
    owner.bootstrap_notes_organization_profile = AsyncMock()
    owner.enabled = True
    owner.outcomes = [NotesFirstLinkResult("complete", complete=True)]

    preview = control.preview(**SCOPE)
    assert preview.can_run and preview.can_prepare_notes_organization
    assert (
        await control.run_once(**SCOPE, expected_notes_target=owner.target)
    ).status == "success"
    organization.advance_enrollment.assert_not_awaited()
    result = await control.run_once(
        **SCOPE,
        domains=NOTES_ORGANIZATION_DOMAINS,
        prepare_notes_organization_only=True,
        require_approved_notes_organization=True,
    )
    assert result.status == "success"
    assert result.preview.can_run and not result.preview.can_prepare_notes_organization
    organization.advance_enrollment.assert_awaited_once()
    control.local_first_sync_service.sync_once.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_collision_shows_review_without_exposing_private_comparison(
    controls,
):
    control, owner = controls
    owner.enabled = True
    owner.outcomes = [
        NotesFirstLinkResult(
            "remote",
            reason="note_identity_collision",
            object_id="private comparison id",
            review_token="private review token",
        )
    ]
    result = await control.run_once(**SCOPE)
    assert result.status == "conflict"
    assert "review" in result.user_message
    assert "private" not in repr(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "copy"),
    [
        ("unsupported_note_payload", "format"),
        ("unsupported_note_dependencies", "linked"),
        ("note_payload_hash_mismatch", "integrity"),
        ("invalid_capture_page", "inventory"),
    ],
)
async def test_native_run_preserves_recognized_owner_reason(controls, reason, copy):
    control, owner = controls
    owner.enabled = True
    owner.outcomes = [
        NotesFirstLinkResult("remote", reason=reason, object_id="private")
    ]
    result = await control.run_once(**SCOPE)
    assert result.summary["reason"] == reason and copy in result.user_message.lower()
    assert "private" not in repr(result)


@pytest.mark.asyncio
async def test_confirmed_generic_run_never_dispatches_to_native_notes(controls):
    control, owner = controls
    owner.enabled = True
    preview = control.preview(**SCOPE)
    result = await control.run_once(
        **SCOPE, expected_profile_target=preview.profile_target
    )
    assert (
        result.status == "blocked"
        and result.summary["reason"] == "sync_selection_changed"
    )
    control.local_first_sync_service.sync_once.assert_not_awaited()


@pytest.mark.bootstrap_profile
def test_app_resolves_the_live_notes_database_and_workspace_at_each_boundary(
    tmp_path, monkeypatch
):
    from Tests.UI.app_factory import (
        _build_test_app,
        attach_chachanotes_db,
        set_runtime_source_state,
    )
    from tldw_chatbook.app_service_wiring import _install_deferred_notes_sync_facades
    from tldw_chatbook.runtime_policy import RuntimeSourceState

    app = _build_test_app()
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server", active_server_id="home", server_configured=True
        ),
    )
    app.workspace_registry_service.ensure_default_workspace()
    enroll(app.sync_state_repository, organization=True)
    db = attach_chachanotes_db(app, db_path=tmp_path / "before.db")
    replacement = attach_chachanotes_db(app, db_path=tmp_path / "after.db")
    owner = NativeOwner(replacement)
    monkeypatch.setattr(
        app.server_sync_service,
        "preview_manual_database_notes",
        owner.preview_manual_database_notes,
        raising=False,
    )
    control = app.manual_sync_control_service
    assert _install_deferred_notes_sync_facades(app)
    deferred = app.notes_organization_sync_service
    preview = control.preview(**SCOPE)
    assert preview.can_enable_notes and preview.can_prepare_notes_organization
    assert app.notes_organization_sync_service is deferred
    allows = app.server_sync_service.manual_notes_scope_is_current
    assert allows(replacement, **SCOPE)
    assert not allows(db, **SCOPE)

    other = app.workspace_registry_service.create_workspace(
        workspace_id="other", name="another workspace"
    )
    app.workspace_registry_service.set_active_workspace(other.workspace_id)
    assert not allows(replacement, **SCOPE)
    app.workspace_registry_service.set_active_workspace("workspace-default")
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="local", active_server_id="home", server_configured=True
        ),
    )
    assert allows(replacement, **SCOPE)
    enroll(app.sync_state_repository, manual_database_notes={"selected": True})
    reattached = []
    monkeypatch.setattr(
        app.server_sync_service,
        "reattach_manual_database_notes",
        lambda db, **scope: reattached.append((db, scope)),
        raising=False,
    )
    app._reattach_manual_database_notes()
    assert reattached == [(replacement, SCOPE)]
    set_runtime_source_state(app, RuntimeSourceState(active_source="local"))
    assert not allows(replacement, **SCOPE)
    app._reattach_manual_database_notes()
    assert reattached == [(replacement, SCOPE)]


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize("workspace", ["workspace-default", None])
async def test_first_offline_edit_after_returning_to_the_enrolled_workspace(
    tmp_path, monkeypatch, workspace
):
    from Tests.Sync_Interop.test_manual_database_notes import (
        DOMAINS,
        PROOF,
        SCOPE as enrolled_scope,
        SettingsHome,
    )
    from Tests.UI.app_factory import (
        _build_test_app,
        attach_chachanotes_db,
        set_runtime_source_state,
    )
    from tldw_chatbook.Sync_Interop import notes_purge_sync
    from tldw_chatbook.runtime_policy import RuntimeSourceState

    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.ensure_default_workspace()
    if workspace is None:
        registry.clear_active_workspace()
    scope = {**enrolled_scope, "workspace_scope": workspace}
    home = SettingsHome()
    home.notes_capture_identity = lambda server, account: "original-target"
    app.server_sync_service.client_provider = app.server_context_provider = home
    monkeypatch.setattr(notes_purge_sync, "replica_proof", lambda *a, **kw: PROOF)
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server",
            active_server_id="home",
            server_configured=True,
        ),
    )
    db = attach_chachanotes_db(app, db_path=tmp_path / "selected.db")
    app.sync_state_repository.set_sync_v2_profile_state(
        **scope,
        profile_mode="local_first_sync",
        device_id="device",
        dataset_id="ds",
        capabilities=home.capabilities().model_dump(),
        dry_run_metadata={
            "enrollment_only": True,
            "domains": DOMAINS,
            "encryption_policy": "server_trusted_v1",
        },
    )
    enabled = await app.manual_sync_control_service.enable_notes(**scope)
    assert enabled.notes_enabled, enabled.user_message
    registry.create_workspace(workspace_id="named-workspace", name="Named")
    registry.set_active_workspace("named-workspace")
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="local",
            active_server_id="home",
            server_configured=True,
        ),
    )
    home.calls.clear()
    monkeypatch.setattr(
        home,
        "sync_client_for_principal",
        lambda *args: pytest.fail("offline capture opened a transport"),
    )
    reopened = attach_chachanotes_db(app, db_path=db.db_path)
    app._reattach_manual_database_notes()
    assert getattr(reopened, "_notes_publication", None) is None

    if workspace is None:
        registry.clear_active_workspace()
    else:
        registry.set_active_workspace(workspace)
    note = reopened.add_note("Offline", "First version")
    assert reopened.update_note(
        note, {"content": "Edited after returning"}, expected_version=1
    )
    with reopened.transaction() as cursor:
        changes = cursor.execute(
            "SELECT operation, payload_json FROM note_sync_first_link_changes WHERE local_note_id=? ORDER BY local_version",
            (note,),
        ).fetchall()
    assert [row["operation"] for row in changes] == ["create", "edit"]
    assert "Edited after returning" in changes[1]["payload_json"]
    assert not home.calls


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_library_trash_reads_only_the_active_enrolled_account(
    tmp_path, monkeypatch
):
    from Tests.UI.app_factory import (
        _build_test_app,
        attach_chachanotes_db,
        set_runtime_source_state,
    )
    from tldw_chatbook.runtime_policy import RuntimeSourceState

    app = _build_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "notes.db")
    app.workspace_registry_service.ensure_default_workspace()
    context = SimpleNamespace(
        active_server_id="home", auth_token="e30.eyJzdWIiOiJhbGljZSJ9.c2ln"
    )
    monkeypatch.setattr(
        app.server_context_provider, "get_active_context", lambda: context
    )
    calls = []
    switch_during_read = False

    def list_selected(source, *, limit, offset, **scope):
        assert source is db and (limit, offset) == (10, 1)
        assert scope == {**SCOPE, "authenticated_principal_id": "jwt-sub:alice"}
        calls.append(scope)
        if switch_during_read:
            context.auth_token = "e30.eyJzdWIiOiJib2IifQ.c2ln"
        return {
            "items": [{"id": "owned-note", "title": "private Trash title"}],
            "total": 2,
        }

    monkeypatch.setattr(
        app.server_sync_service,
        "list_enrolled_database_notes_trash",
        list_selected,
        raising=False,
    )
    control = app.manual_sync_control_service
    assert await control.list_enrolled_notes_trash(limit=10, offset=1) is None
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server", active_server_id="home", server_configured=True
        ),
    )
    assert await control.list_enrolled_notes_trash(limit=10, offset=1) is None
    enroll(
        app.sync_state_repository,
        scope={**SCOPE, "authenticated_principal_id": "jwt-sub:alice"},
        manual_database_notes={"domain": "notes.note"},
    )
    page = await control.list_enrolled_notes_trash(limit=10, offset=1)
    assert page["items"][0]["title"] == "private Trash title" and page["total"] == 2
    switch_during_read = True
    assert await control.list_enrolled_notes_trash(limit=10, offset=1) is None
    assert len(calls) == 2
