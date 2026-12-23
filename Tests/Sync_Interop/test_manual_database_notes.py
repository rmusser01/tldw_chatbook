"""Database Notes activation binds one product, enrolled device and deletion home."""

from contextlib import contextmanager, nullcontext

import pytest

from Tests.Sync_Interop.test_notes_first_link_run import Home
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop import notes_purge_sync
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.Sync_Interop.sync_state import SyncV2EnrollmentError
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.tldw_api.exceptions import APIResponseError
from tldw_chatbook.tldw_api.sync_schemas import SyncV2CapabilitiesResponse

SCOPE = dict(
    server_profile_id="home",
    authenticated_principal_id="alice",
    workspace_scope="workspace-default",
)
DOMAINS = ["notes.note", "chat.conversation", "chat.message"]
PROOF = "12" * 32


class SettingsHome(Home):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.proof = PROOF
        self.revoked = False
        self.feature = True
        self.default_exists = True
        self.generation = "generation-a"
        self.next_id = None
        self.registered = True
        self.supports_proof = True
        self.reservation_feature = None
        self.on_feed = None

    @contextmanager
    def sync_client_for_principal(self, server, principal):
        if (server, principal) != ("home", "alice"):
            raise ValueError("credential changed")
        yield self

    def build_client(self):
        return self

    def capabilities(self, dataset=None):
        return SyncV2CapabilitiesResponse(
            domains=DOMAINS,
            supported_adapter_versions={d: [1] for d in DOMAINS},
            writable_adapter_versions={d: [1] for d in DOMAINS},
            operations={d: ["upsert", "tombstone"] for d in DOMAINS},
            encryption={"policy": "server_trusted_v1", "ready": True},
            encryption_policies=["server_trusted_v1"],
            compatibility_flags={"notes_purge_device_proof_v1": self.supports_proof,
                                 **({self.reservation_feature: True} if self.reservation_feature else {})},
            features={
                "notes.purge.v1": {
                    "authority_id": "home-ledger",
                    "owner_id": self.owner,
                    "dataset_generation": self.generation,
                    "version": 1,
                    "available": True,
                }
            }
            if dataset == "ds" and self.feature
            else {},
        )

    async def get_sync_v2_capabilities(self, *, dataset_id=None):
        self.calls.append("capabilities")
        return self.capabilities(dataset_id)

    async def get_sync_v2_profile(self, *, device_id):
        self.calls.append("profile")
        profile = await super().get_sync_v2_profile(device_id=device_id)
        profile.capabilities = self.capabilities("ds")
        profile.device.registered = self.registered and not self.revoked
        if self.default_exists:
            profile.dataset.domains = DOMAINS
        else:
            profile.profile_bootstrapped = False
            profile.dataset = None
            profile.active_dataset_id = None
        return profile

    async def register_sync_v2_device(self, req):
        from tldw_chatbook.tldw_api.sync_schemas import SyncV2DeviceRegisterResponse

        self.calls.append(("register", tuple(req.supported_domains)))
        return SyncV2DeviceRegisterResponse(device_id=req.device_id)

    async def bootstrap_sync_v2_profile(self, req):
        self.bootstrap_features = req.client_instance
        self.calls.append(("bootstrap", tuple(req.requested_domains)))
        self.default_exists = self.registered = True
        return await self.get_sync_v2_profile(device_id=req.device_id)

    async def get_sync_v2_notes_first_link_inventory(self, **kwargs):
        self.calls.append("inventory")
        return await super().get_sync_v2_notes_first_link_inventory(**kwargs)

    async def get_notes_purge_barriers(self, *, scope, device_id, proof, **kwargs):
        self.calls.append("barriers")
        if self.on_feed:
            self.on_feed()
        if proof != self.proof:
            raise APIResponseError(
                409,
                "PRIVATE",
                {"detail": {"error_code": "notes_purge_replica_mismatch"}},
            )
        return dict(barriers=[], next_after=0, through=0, has_more=False)


@pytest.fixture
def owner(tmp_path, monkeypatch):
    db = CharactersRAGDB(tmp_path / "library.db", client_id="local")
    state = SyncStateRepository(tmp_path / "sync.db")
    home = SettingsHome()
    monkeypatch.setattr(notes_purge_sync, "replica_proof", lambda *a, **kw: PROOF)
    state.set_sync_v2_profile_state(
        **SCOPE,
        profile_mode="local_first_sync",
        device_id="device",
        dataset_id="legacy-dataset",
        capabilities=home.capabilities().model_dump(),
        dataset_cursors={"chat.message": "17"},
        dry_run_metadata={
            "enrollment_only": True,
            "encryption_policy": "server_trusted_v1",
            "domains": DOMAINS,
        },
    )
    service = ServerSyncService(None, client_provider=home, state_repository=state)
    try:
        yield db, state, service, home
    finally:
        db.close_connection()
        state.close()


@pytest.mark.asyncio
async def test_only_explicit_enable_selects_the_home_notes_owner(owner):
    db, state, service, home = owner
    db.add_note("PRIVATE TITLE", "PRIVATE BODY")
    before = service.preview_manual_database_notes(db, **SCOPE)
    assert before["can_enable"] and not before["enabled"]
    assert before["local_count"] == before["pending_count"] == 1
    assert not home.calls and "PRIVATE" not in repr(before)
    assert (
        await service.run_manual_database_notes(db, **SCOPE)
    ).reason == "notes_not_enabled"
    assert not home.calls
    home.default_exists = False
    enabled = await service.enable_manual_database_notes(
        db, **SCOPE, expected_target=before["target"]
    )
    assert enabled["enabled"] and enabled["reason"] is None
    assert "barriers" in home.calls and ("bootstrap", ("notes.note",)) in home.calls
    assert not home.keys
    profile = state.get_sync_v2_profile_state(**SCOPE)
    assert profile["dataset_id"] == "legacy-dataset"
    assert profile["dataset_cursors"] == {"chat.message": "17"}
    metadata = profile["dry_run_metadata"]
    assert metadata["enrollment_only"] is True and metadata["domains"] == DOMAINS
    assert metadata["manual_database_notes"]["domain"] == "notes.note"
    assert metadata["manual_database_notes"]["dataset_id"] == "ds"
    assert (
        not db.get_connection()
        .execute("SELECT 1 FROM note_sync_replica_receipts")
        .fetchone()
    )
    home.calls.clear()
    resumed = CharactersRAGDB(db.db_path, client_id="restarted")
    try:
        assert service.reattach_manual_database_notes(resumed, **SCOPE)
        resumed.add_note("Second", "during restart")
        after = service.preview_manual_database_notes(resumed, **SCOPE)
        assert after["enabled"] and after["pending_count"] == 2 and not home.calls
        assert (
            resumed.get_connection()
            .execute("SELECT operation FROM note_sync_first_link_changes")
            .fetchone()[0]
            == "create"
        )
        page = await service.run_manual_database_notes(resumed, **SCOPE, max_pages=1)
        assert page.reason is None and page.phase == "remote"
        assert home.calls.index("barriers") < len(home.calls) and home.keys == [None]
    finally:
        resumed.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,reason",
    [
        ("revoked", "device_revoked"),
        ("old", "server_upgrade_required"),
        ("no_ledger", "notes_purge_recovery_unavailable"),
        ("proof", "replica_proof_unavailable"),
        ("permission", "permission_denied"),
        ("quota", "quota_exceeded"),
        ("switched", "source_unavailable"),
    ],
)
async def test_failed_selection_never_claims_a_product_or_cursor(owner, case, reason):
    db, state, service, home = owner
    before = state.get_sync_v2_profile_state(**SCOPE)
    if case == "revoked":
        home.revoked = True
    if case in {"old", "no_ledger"}:
        home.feature = False
        home.supports_proof = case != "old"
    if case == "proof":
        home.proof = "34" * 32
    if case in {"permission", "quota"}:
        home.failure = APIResponseError(
            403 if case == "permission" else 429, "PRIVATE BODY"
        )
    if case == "switched":
        service.manual_notes_scope_is_current = lambda *_: True
        home.on_feed = lambda: setattr(
            service, "manual_notes_scope_is_current", lambda *_: False
        )
    result = await service.enable_manual_database_notes(db, **SCOPE)
    assert (
        result["reason"] == reason
        and not result["enabled"]
        and "PRIVATE" not in repr(result)
    )
    assert state.get_sync_v2_profile_state(**SCOPE) == before
    assert (
        not db.get_connection()
        .execute("SELECT 1 FROM note_sync_publish_bindings")
        .fetchone()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ready_before_draft", [False, True])
@pytest.mark.parametrize("sync_before_save", [False, True])
async def test_blank_library_draft_publishes_its_first_saved_contents(
    owner, ready_before_draft, sync_before_save
):
    from Tests.Sync_Interop.test_notes_publication import Transport

    db, _, service, home = owner
    receiver = Transport()

    async def accept(request):
        response = await receiver.push_sync_v2_envelopes(request)
        home.watermark = response.accepted[0].server_cursor
        return response

    home.push_sync_v2_envelopes = accept
    assert (await service.enable_manual_database_notes(db, **SCOPE))["enabled"]
    if ready_before_draft:
        assert (await service.run_manual_database_notes(db, **SCOPE)).complete
    note = db.add_note("Untitled Note", "")
    if sync_before_save:
        held = await service.run_manual_database_notes(db, **SCOPE)
        assert held.reason == "unsupported_note_payload" and not receiver.requests
        assert service.preview_manual_database_notes(db, **SCOPE)["pending_count"] == 1
    db.update_note(
        note, {"title": "My own Note", "content": "saved body"}, expected_version=1
    )
    db.update_note(note, {"content": "next edit"}, expected_version=2)
    for _ in range(12):
        step = await service.run_manual_database_notes(db, **SCOPE, max_pages=1)
        assert step.reason is None
        if len(receiver.requests) == 2:
            break
    assert [
        (r.envelopes[0].base_object_revision, r.envelopes[0].payload["content"])
        for r in receiver.requests
    ] == [(None, "saved body"), (1, "next edit")]
    assert all(r.envelopes[0].object_id == note for r in receiver.requests)
    assert service.preview_manual_database_notes(db, **SCOPE)["pending_count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("offline", [False, True])
async def test_preparing_organization_preserves_the_enabled_notes_replica(
    owner, offline
):
    from Tests.Sync_Interop.test_notes_organization_enrollment import _profile
    from Tests.Sync_Interop.test_server_sync_service import _server_runtime_state
    from tldw_chatbook.runtime_policy.enforcement import ServicePolicyEnforcer

    db, state, service, home = owner
    service.policy_enforcer = ServicePolicyEnforcer(
        state_provider=_server_runtime_state
    )
    profile = state.get_sync_v2_profile_state(**SCOPE)
    state.set_sync_v2_profile_state(
        **SCOPE,
        profile_mode=profile["profile_mode"],
        device_id="device",
        dataset_id="ds",
        dataset_cursors=profile["dataset_cursors"],
        capabilities=profile["capabilities"],
        dry_run_metadata=profile["dry_run_metadata"],
    )
    selected = await service.enable_manual_database_notes(db, **SCOPE)
    before = state.get_sync_v2_profile_state(**SCOPE)

    async def organization_profile(*, device_id):
        if offline:
            raise RuntimeError("offline")
        result = _profile()
        result["user_id"] = home.owner
        result["active_dataset_id"] = result["dataset"]["dataset_id"] = "ds"
        result["device"]["device_id"] = device_id
        return result

    home.get_sync_v2_profile = organization_profile
    if offline:
        with pytest.raises(RuntimeError, match="offline"):
            await service.bootstrap_notes_organization_profile(
                **SCOPE, display_name="Laptop"
            )
    else:
        result = await service.bootstrap_notes_organization_profile(
            **SCOPE, display_name="Laptop"
        )
        assert result["dataset"]["notes_organization"]["state"] == "ready"
    after = state.get_sync_v2_profile_state(**SCOPE)
    assert after["updated_at"] == before["updated_at"]
    assert after["dataset_cursors"] == before["dataset_cursors"]
    assert (
        service.preview_manual_database_notes(db, **SCOPE)["target"]
        == selected["target"]
    )
    assert service.reattach_manual_database_notes(db, **SCOPE)


@pytest.mark.asyncio
async def test_organization_cannot_move_the_selected_legacy_enrollment(owner):
    db, state, service, home = owner
    assert (await service.enable_manual_database_notes(db, **SCOPE))["enabled"]
    before = state.get_sync_v2_profile_state(**SCOPE)
    home.calls.clear()
    with pytest.raises(ValueError, match="dataset"):
        await service.bootstrap_notes_organization_profile(
            **SCOPE, display_name="Laptop"
        )
    assert not home.calls and state.get_sync_v2_profile_state(**SCOPE) == before
    assert service.preview_manual_database_notes(db, **SCOPE)["enabled"]


@pytest.mark.asyncio
async def test_changed_authority_or_product_cannot_receive_or_publish(owner, tmp_path):
    db, state, service, home = owner
    enabled = await service.enable_manual_database_notes(db, **SCOPE)
    assert enabled["enabled"]
    replacement = CharactersRAGDB(tmp_path / "replacement.db", client_id="other")
    try:
        assert (
            service.preview_manual_database_notes(replacement, **SCOPE)["reason"]
            == "storage_changed"
        )
        assert (
            await service.run_manual_database_notes(replacement, **SCOPE)
        ).reason == "storage_changed"
        assert (
            not replacement.get_connection()
            .execute("SELECT 1 FROM note_sync_publish_bindings")
            .fetchone()
        )
    finally:
        replacement.close_connection()
    home.generation = "replacement"
    result = await service.run_manual_database_notes(
        db, **SCOPE, expected_target=enabled["target"]
    )
    assert result.reason == "notes_purge_recovery_unavailable"
    assert not home.keys and not result.remote_cursor
    assert (
        db.get_connection()
        .execute("SELECT remote_cursor FROM note_sync_first_links")
        .fetchone()[0]
        == 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("feature", ["manual_profile_reservation_v1", "reading_bookmarks_v1"])
async def test_fresh_enrollment_joins_the_authenticated_default_home_without_content(
    owner, feature,
):
    _, state, service, home = owner
    state.clear_server_profile_state(server_profile_id="home")
    home.default_exists = home.registered = False
    home.reservation_feature = feature
    result = await service.run_v2_dry_run(
        **SCOPE,
        display_name="Laptop",
        domains=DOMAINS,
        encryption_policy="server_trusted_v1",
        enrollment_only=True,
    )
    assert result["dataset_id"] == "ds" and result["domains"] == DOMAINS
    assert result["enrollment_only"] and "manual_database_notes" not in result
    assert ("register", ()) in home.calls
    assert ("bootstrap", ()) in home.calls
    assert home.bootstrap_features.get(feature) is True
    assert not home.keys and "barriers" not in home.calls


@pytest.mark.asyncio
async def test_fresh_enrollment_refuses_a_credential_client_that_is_not_the_service_client(
    owner,
):
    """TASK-47961: the enrolled credential must yield this service's client."""
    _, state, service, home = owner
    state.clear_server_profile_state(server_profile_id="home")
    home.default_exists = home.registered = False
    home.reservation_feature = "manual_profile_reservation_v1"
    other = SettingsHome()
    home.sync_client_for_principal = lambda server, principal: nullcontext(other)

    with pytest.raises(SyncV2EnrollmentError, match="account changed"):
        await service.run_v2_dry_run(
            **SCOPE,
            display_name="Laptop",
            domains=DOMAINS,
            encryption_policy="server_trusted_v1",
            enrollment_only=True,
        )

    for client in (home, other):
        assert not {
            c for c in client.calls if isinstance(c, tuple) and c[0] in {"register", "bootstrap"}
        }


@pytest.mark.asyncio
async def test_new_settings_enrollment_refuses_older_home_before_registering_any_domain(owner):
    _, state, service, home = owner
    state.clear_server_profile_state(server_profile_id="home")

    with pytest.raises(ValueError, match="upgrade|Upgrade"):
        await service.run_v2_dry_run(**SCOPE, display_name="Laptop", domains=DOMAINS,
                                     encryption_policy="server_trusted_v1", enrollment_only=True)

    assert home.calls == ["capabilities"]
    assert state.get_sync_v2_profile_state(**SCOPE) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reservation", [None, "reading_bookmarks_v1"])
async def test_media_only_selection_on_older_enrollment_never_requests_notes_or_chat(
    owner, tmp_path, monkeypatch, reservation
):
    from unittest.mock import AsyncMock

    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.Sync_Interop import manual_media, media_originals

    _, state, service, home = owner
    home.default_exists = False
    home.reservation_feature = reservation
    caps = home.capabilities().model_dump()
    caps["compatibility_flags"][manual_media.FEATURE] = True
    state.refresh_sync_v2_profile_capabilities(**SCOPE, device_id="device", dataset_id="legacy-dataset", capabilities=caps)
    probe = AsyncMock(return_value=True)
    monkeypatch.setattr(media_originals, "probe_media_originals", probe)
    media = MediaDatabase(str(tmp_path / "media.db"), "local")
    try:
        target = manual_media.preview(service, media, SCOPE)["media_target"]
        result = await manual_media.exchange(service, media, SCOPE, target, enabling=True)
        if reservation:
            refreshed = manual_media.preview(service, media, SCOPE)
            assert refreshed["media_enabled"] and refreshed["media_target"] != target
            assert result == {"enabled": True, "target": refreshed["media_target"]}
            assert ("bootstrap", ()) in home.calls
            assert home.bootstrap_features.get(reservation) is True
            probe.assert_awaited_once()
        else:
            assert result == {"reason": "server_upgrade_required"}
            assert not any(isinstance(call, tuple) and call[0] == "bootstrap" for call in home.calls)
            probe.assert_not_awaited()
    finally:
        media.close_connection()


@pytest.mark.asyncio
async def test_quota_refusal_keeps_exact_local_mutation_retryable(owner):
    from tldw_chatbook.tldw_api.sync_schemas import SyncV2PushResponse

    db, _, service, home = owner
    await service.enable_manual_database_notes(db, **SCOPE)
    db.add_note("Private", "private note text", note_id="pending")
    requests = []

    async def refuse(request):
        requests.append(request.model_dump_json())
        return SyncV2PushResponse(
            dataset_id="ds",
            rejected=[
                dict(
                    client_envelope_id=request.envelopes[0].client_envelope_id,
                    error_code="payload_too_large",
                    retryable=False,
                    message="PRIVATE server detail",
                )
            ],
        )

    home.push_sync_v2_envelopes = refuse
    for _ in range(2):
        result = await service.run_manual_database_notes(db, **SCOPE)
        assert result.reason == "quota_exceeded" and "PRIVATE" not in repr(result)
        assert result.remote_cursor == 0
    assert len(requests) == 2 and requests[0] == requests[1]
    assert db.get_note_by_id("pending")["content"] == "private note text"
    assert service.preview_manual_database_notes(db, **SCOPE)["pending_count"] == 1


@pytest.mark.asyncio
async def test_old_confirmations_and_other_workspaces_do_not_contact_home(owner):
    db, state, service, home = owner
    before = service.preview_manual_database_notes(db, **SCOPE)
    other = await service.enable_manual_database_notes(
        db, **{**SCOPE, "workspace_scope": "named"}
    )
    assert other["reason"] == "scope_ineligible"
    assert not home.calls
    stale = await service.enable_manual_database_notes(
        db, **SCOPE, expected_target=("previous",)
    )
    assert stale["reason"] == "source_unavailable" and not home.calls
    assert (
        "manual_database_notes"
        not in state.get_sync_v2_profile_state(**SCOPE)["dry_run_metadata"]
    )
    assert before["target"]


@pytest.mark.asyncio
async def test_enrolled_local_editor_can_capture_with_the_retained_home_credential(
    owner, tmp_path, monkeypatch
):
    from dataclasses import replace
    from Tests.RuntimePolicy.test_server_context_provider import (
        _authority_provider,
        _commit_runtime_state,
        _runtime_context,
    )
    from tldw_chatbook.runtime_policy.server_credentials import (
        SERVER_CREDENTIAL_ACCESS_TOKEN,
    )
    from tldw_chatbook.runtime_policy.server_event_scope import (
        event_principal_id_from_active_context,
    )

    db, state, _, home = owner
    runtime = _runtime_context(active_server_id="home")
    provider, targets, credentials, _ = _authority_provider(
        tmp_path, monkeypatch, [home], runtime_context=runtime
    )
    principal = event_principal_id_from_active_context(provider.get_active_context())
    scope = {**SCOPE, "authenticated_principal_id": principal}
    state.set_sync_v2_profile_state(
        **scope,
        profile_mode="local_first_sync",
        device_id="device",
        dataset_id="ds",
        capabilities=home.capabilities().model_dump(),
        dry_run_metadata=dict(
            enrollment_only=True, domains=DOMAINS, encryption_policy="server_trusted_v1"
        ),
    )
    service = ServerSyncService(None, client_provider=provider, state_repository=state)
    assert (await service.enable_manual_database_notes(db, **scope))["enabled"]
    home.calls.clear()
    _commit_runtime_state(runtime, replace(runtime.state, active_source="local"))
    restarted = CharactersRAGDB(db.db_path, client_id="after-restart")
    try:
        assert service.reattach_manual_database_notes(restarted, **scope)
        assert not service.preview_manual_database_notes(restarted, **scope)["enabled"]
        restarted.add_note("Local", "Offline edit", note_id="local")
        assert (
            await service.run_manual_database_notes(restarted, **scope)
        ).reason == "source_unavailable"
        target = targets.get_target("home")
        targets.save_targets([replace(target, base_url="https://new.example.org")])
        restarted.add_note("Changed home", "private", note_id="switched")
        targets.save_targets([target])
        credentials.set_secret(
            "home", SERVER_CREDENTIAL_ACCESS_TOKEN, "different-account"
        )
        restarted.add_note("Other account", "private", note_id="other")
        changes = (
            restarted.get_connection()
            .execute(
                "SELECT local_note_id,operation FROM note_sync_first_link_changes ORDER BY local_note_id"
            )
            .fetchall()
        )
        assert [tuple(row) for row in changes] == [
            ("local", "create"),
            ("other", "unverified"),
            ("switched", "unverified"),
        ]
        assert not home.calls
    finally:
        restarted.close_connection()


@pytest.mark.asyncio
async def test_library_purge_follows_selected_home_after_legacy_enrollment(owner):
    db, _, service, _ = owner
    assert (await service.enable_manual_database_notes(db, **SCOPE))["enabled"]
    purges = notes_purge_sync.for_library_database(service, db)
    assert purges.writer.replica.dataset_id == "ds"
    assert purges.recovery_scope["dataset_generation"] == "generation-a"


@pytest.mark.asyncio
async def test_linked_library_purge_lookup_keeps_no_worker_connection(owner):
    """An idle lookup lease would stop a backup or restore from pausing the app."""
    import threading

    from tldw_chatbook.Backup_Recovery import storage_admission

    db, _, service, _ = owner
    assert (await service.enable_manual_database_notes(db, **SCOPE))["enabled"]
    assert (await notes_purge_sync.for_verified_library(service, db)) is not None
    with storage_admission._lock:
        assert not [
            lease
            for lease in storage_admission._live_leases
            if lease.resource_path == db.db_path
            and lease.resource_thread is not threading.current_thread()
        ]


@pytest.mark.asyncio
async def test_server_trash_pages_only_witnessed_notes_of_the_selected_home(owner):
    from Tests.Sync_Interop.test_notes_replica_repository import envelope

    db, _, service, home = owner
    chosen = await service.enable_manual_database_notes(db, **SCOPE)
    replica = db._notes_publication.replica
    for i in range(2):
        note_id = f"owned-{i}"
        head = envelope(
            object_id=note_id, client_envelope_id=f"create-{i}", server_cursor=i * 2 + 1
        )
        assert replica.apply_note_envelope(head)["status"] == "applied"
        trash = envelope(
            2,
            previous=head,
            tombstone=True,
            object_id=note_id,
            client_envelope_id=f"trash-{i}",
            server_cursor=i * 2 + 2,
        )
        assert replica.apply_note_envelope(trash)["status"] == "applied"
    db.add_note("Unrelated private title", "PRIVATE BODY", note_id="independent")
    db.soft_delete_note("independent", expected_version=1)
    home.calls.clear()
    policy = []
    service._enforce = policy.append
    first = service.list_enrolled_database_notes_trash(
        db, **SCOPE, limit=1, offset=0, expected_target=chosen["target"]
    )
    second = service.list_enrolled_database_notes_trash(db, **SCOPE, limit=1, offset=1)
    assert first["total"] == second["total"] == 2
    assert [page["items"][0]["id"] for page in [first, second]] == [
        "owned-1",
        "owned-0",
    ]
    assert set(first["items"][0]) == {"id", "title", "last_modified", "version"}
    assert "notes.list.server" in policy and not home.calls
    assert (
        service.list_enrolled_database_notes_trash(
            db, **SCOPE, limit=1, offset=0, expected_target=("stale",)
        )
        is None
    )
    assert (
        service.list_enrolled_database_notes_trash(
            db, **{**SCOPE, "workspace_scope": "other"}, limit=1, offset=0
        )
        is None
    )


@pytest.mark.asyncio
async def test_confirmation_rechecks_push_permission_before_freezing_any_decision(
    owner,
):
    from Tests.Sync_Interop.test_notes_replica_repository import envelope
    from tldw_chatbook.runtime_policy.types import PolicyDeniedError

    db, _, service, home = owner
    await service.enable_manual_database_notes(db, **SCOPE)
    first = envelope()
    replica = db._notes_publication.replica
    assert replica.apply_note_envelope(first)["status"] == "applied"
    db.soft_delete_note(first.object_id, expected_version=1)

    async def preview_plan(*, body, proof):
        return {**body, "plan_id": "plan", "consent_id": "consent"}

    home.preview_notes_purge = preview_plan
    offer = await service.prepare_library_note_purge(db, first.object_id, 2)

    def revoke(action):
        if action == "sync.v2.push.server":
            raise PolicyDeniedError(
                action_id=action,
                reason_code="permission_denied",
                user_message="blocked",
                effective_source="server",
                authority_owner="server",
            )

    service._enforce = revoke
    with pytest.raises(PolicyDeniedError):
        await offer.owner.confirm(offer)
    assert (
        not db.get_connection()
        .execute("SELECT 1 FROM note_sync_purge_decisions")
        .fetchone()
    )


@pytest.mark.asyncio
async def test_target_change_at_consent_commit_does_not_enable_the_replacement(
    owner, monkeypatch
):
    db, state, service, _ = owner
    original = state.select_manual_database_notes

    def switch_during_save(**kwargs):
        service.manual_notes_scope_is_current = lambda *_: False
        return original(**kwargs)

    monkeypatch.setattr(state, "select_manual_database_notes", switch_during_save)
    result = await service.enable_manual_database_notes(db, **SCOPE)
    assert result["reason"] == "source_unavailable"
    assert (
        "manual_database_notes"
        not in state.get_sync_v2_profile_state(**SCOPE)["dry_run_metadata"]
    )
    assert (
        not db.get_connection()
        .execute("SELECT 1 FROM note_sync_publish_bindings")
        .fetchone()
    )


@pytest.mark.asyncio
async def test_competing_product_owner_during_metadata_preflight_cannot_claim_consent(
    owner,
):
    from Tests.Sync_Interop.test_notes_publication import Transport, publisher

    db, state, service, home = owner
    rival = publisher(db, Transport())
    home.on_feed = lambda: rival.attach_writer(last_server_sequence=0)
    before = state.get_sync_v2_profile_state(**SCOPE)
    result = await service.enable_manual_database_notes(db, **SCOPE)
    assert not result["enabled"] and result["reason"] == "scope_ineligible"
    assert state.get_sync_v2_profile_state(**SCOPE) == before
    assert db._notes_publication is rival and not home.keys


@pytest.mark.asyncio
async def test_selected_recipient_reconciles_deletions_from_another_devices_backup(
    owner, tmp_path, monkeypatch
):
    from contextlib import closing
    import sqlite3

    from Tests.Sync_Interop.test_notes_replica_repository import envelope
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDBError

    db, state, service, home = owner
    assert (await service.enable_manual_database_notes(db, **SCOPE))["enabled"]
    selected = state.get_sync_v2_profile_state(**SCOPE)["dry_run_metadata"][
        "manual_database_notes"
    ]
    donor = CharactersRAGDB(tmp_path / "donor.db", client_id="donor")
    donor_proof = "56" * 32
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        lambda _server, _principal, device, **_: (
            donor_proof if device == "old-device" else PROOF
        ),
    )
    other = SyncStateRepository(tmp_path / "donor-state.db")
    backup = tmp_path / "backup.db"
    try:
        other.set_sync_v2_profile_state(
            **SCOPE,
            profile_mode="local_first_sync",
            device_id="old-device",
            dataset_id="legacy-dataset",
            capabilities=home.capabilities().model_dump(),
            dry_run_metadata=dict(
                enrollment_only=True,
                encryption_policy="server_trusted_v1",
                domains=DOMAINS,
            ),
        )
        prior = ServerSyncService(None, client_provider=home, state_repository=other)
        note = donor.add_note("Surviving Note", "ordinary content")
        home.proof = donor_proof
        assert (await prior.enable_manual_database_notes(donor, **SCOPE))["enabled"]
        assert (
            donor._notes_publication.replica.apply_note_envelope(envelope())["status"]
            == "applied"
        )
        with closing(sqlite3.connect(backup)) as target:
            donor.get_connection().backup(target)
    finally:
        donor.close_connection()
        other.close()
    db.close_connection()
    backup.replace(db.db_path)
    home.proof = PROOF
    with pytest.raises(CharactersRAGDBError, match="deletion ledger reconciliation"):
        db.get_note_by_id(note)
    assert (
        service.preview_manual_database_notes(db, **SCOPE)["reason"]
        == "storage_changed"
    )

    replies = []

    async def feed(*, scope, device_id, proof, after, through):
        assert (
            proof == PROOF
            and device_id == "device"
            and scope == selected["purge_scope"]
        )
        removed = dict(
            scope=scope,
            purge_id="removed",
            barrier_sequence=1,
            items=[dict(note_id="note-1", incarnation_id="event-1")],
        )
        return dict(
            through=1,
            next_after=1,
            has_more=False,
            barriers=[removed] if after == 0 else [],
        )

    async def acknowledge(*, body, proof):
        assert proof == PROOF
        replies.append(body)

    home.get_notes_purge_barriers = feed
    home.ack_notes_purge = acknowledge
    monkeypatch.setattr(
        "tldw_chatbook.config.get_chachanotes_db_path", lambda: db.db_path
    )
    monkeypatch.setattr(
        "tldw_chatbook.config.get_notes_sync_state_db_path",
        lambda: tmp_path / "file.db",
    )
    monkeypatch.setattr(
        "tldw_chatbook.RAG_Search.ingestion_indexing.remove_purged_note_projection",
        lambda *args, **kwargs: None,
    )
    home.generation = "unrelated-generation"
    with pytest.raises(notes_purge_sync.PurgeUnavailable):
        await service.reconcile_library_note_purges(db)
    assert replies == []
    home.generation = selected["purge_scope"]["dataset_generation"]
    assert await service.reconcile_library_note_purges(db) == ("note-1",)
    assert [r["device_id"] for r in replies] == ["device"]
    assert (
        db.get_note_by_id("note-1") is None
        and db.get_note_by_id(note)["content"] == "ordinary content"
    )
    assert await service.reconcile_library_note_purges(db) == ()
    assert (
        await service.run_manual_database_notes(db, **SCOPE)
    ).reason == "storage_changed"
    with pytest.raises(PermissionError):
        await db._notes_deletion_recovery.push_next(check_scope=lambda: None)
    db.add_note("Local after restore", "kept local")
    assert (
        not db.get_connection()
        .execute("SELECT 1 FROM note_sync_publish_intents")
        .fetchone()
    )


@pytest.mark.asyncio
async def test_recovered_installation_generation_invalidates_an_old_selection(
    owner, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import isolated_restore

    db, _, service, home = owner
    generation = ["original"]
    monkeypatch.setattr(
        isolated_restore, "verified_data_identity", lambda: ("native", generation[0])
    )
    selected = await service.enable_manual_database_notes(db, **SCOPE)
    assert selected["enabled"]
    home.calls.clear()
    generation[0] = "restored"
    assert (
        service.preview_manual_database_notes(db, **SCOPE)["reason"]
        == "storage_changed"
    )
    assert (
        await service.run_manual_database_notes(db, **SCOPE)
    ).reason == "storage_changed"
    assert not home.calls


@pytest.mark.asyncio
async def test_background_reattach_and_manual_run_share_one_publication_owner(
    owner, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tldw_chatbook.Notes.notes_publication import NotesPublication

    db, _, service, _ = owner
    assert (await service.enable_manual_database_notes(db, **SCOPE))["enabled"]
    restarted = CharactersRAGDB(db.db_path, client_id="restart")
    installing, release, second_started, duplicate = Event(), Event(), Event(), Event()
    original = NotesPublication.attach_writer

    def install_once(writer, **kwargs):
        if installing.is_set():
            duplicate.set()
        else:
            installing.set()
            assert release.wait(10)
        return original(writer, **kwargs)

    def second():
        second_started.set()
        return service.reattach_manual_database_notes(restarted, **SCOPE)

    monkeypatch.setattr(NotesPublication, "attach_writer", install_once)
    try:
        with ThreadPoolExecutor(2) as workers:
            first = workers.submit(
                service.reattach_manual_database_notes, restarted, **SCOPE
            )
            assert installing.wait(10)
            other = workers.submit(second)
            assert second_started.wait(10)
            duplicate.wait(0.5)
            release.set()
            assert first.result() and other.result()
        assert not duplicate.is_set()
    finally:
        release.set()
        restarted.close_connection()
