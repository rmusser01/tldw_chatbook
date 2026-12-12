from types import SimpleNamespace
from uuid import uuid4

import pytest

from tldw_chatbook.Sync_Interop.reading_contract import FEATURE
from tldw_chatbook.Sync_Interop.reading_control import (
    ReadingUnavailable,
    remote_target,
    remote_selection,
    reading_run_lock,
)
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository


def profile():
    return dict(
        device=dict(device_id="A", registered=True, client_type="chatbook"),
        user_id="42",
        profile_bootstrapped=True,
        active_dataset_id="default",
        dataset=dict(
            dataset_id="default",
            scope="personal",
            default_personal=True,
            encryption_policy="server_trusted_v1",
            client_family="chatbook",
        ),
        capabilities=dict(
            compatibility_flags={FEATURE: True},
            encryption={"ready": True, "policy": "server_trusted_v1"},
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage", ["old", "other-device", "other-dataset", "wrong-family", "no-encryption"]
)
async def test_rejects_incompatible_or_unscoped_home_before_content(damage):
    data = profile()
    if damage == "old":
        data["capabilities"]["compatibility_flags"] = {}
    elif damage == "other-device":
        data["device"]["device_id"] = "B"
    elif damage == "wrong-family":
        data["dataset"]["client_family"] = "other"
    elif damage == "no-encryption":
        data["capabilities"]["encryption"]["ready"] = False
    else:
        data["active_dataset_id"] = "different"

    async def get(**kwargs):
        return data

    with pytest.raises(ReadingUnavailable):
        await remote_target(
            SimpleNamespace(get_sync_v2_profile=get),
            device_id="A",
            allow_bootstrap=True,
        )


@pytest.mark.asyncio
async def test_only_confirmed_enable_bootstraps_and_preserves_authenticated_user():
    initial = {
        **profile(),
        "active_dataset_id": None,
        "profile_bootstrapped": False,
        "dataset": None,
    }
    calls = []

    async def get(**kwargs):
        return initial

    async def bootstrap(request):
        calls.append(request.device_id)
        return profile()

    client = SimpleNamespace(
        get_sync_v2_profile=get, bootstrap_sync_v2_profile=bootstrap
    )
    with pytest.raises(ReadingUnavailable):
        await remote_target(client, device_id="A")
    assert not calls
    assert await remote_target(client, device_id="A", allow_bootstrap=True) == (
        "42",
        "default",
    )
    initial["user_id"] = "different"
    with pytest.raises(ReadingUnavailable):
        await remote_target(client, device_id="A", allow_bootstrap=True)


@pytest.mark.asyncio
async def test_selection_requires_matching_device_and_strict_boolean():
    scope = {"device_id": "A", "dataset_id": "D"}

    async def request(*args, **kwargs):
        return {**scope, "owner_epoch": str(uuid4()), "selected": 1}

    with pytest.raises(ValueError):
        await remote_selection(SimpleNamespace(request=request), scope)


def test_cross_process_lock_does_not_admit_a_second_file_handle(tmp_path):
    database = tmp_path / "collections.db"
    database.touch()
    with reading_run_lock(database):
        with pytest.raises(ReadingUnavailable), reading_run_lock(database):
            pass
    with reading_run_lock(database):
        pass


def test_selection_updates_observed_enrollment_only_and_retains_other_metadata(
    tmp_path,
):
    repo = SyncStateRepository(tmp_path / "state.db")
    scope = dict(
        server_profile_id="home",
        workspace_scope=None,
        authenticated_principal_id="person",
    )
    profile = repo.set_sync_v2_profile_state(
        **scope,
        profile_mode="local_first_sync",
        device_id="A",
        dataset_id="D",
        dry_run_metadata={
            "enrollment_only": True,
            "encryption_policy": "server_trusted_v1",
            "domains": ["notes.note"],
        },
        dataset_cursors={"D": 3},
    )
    args = {
        **scope,
        "device_id": "A",
        "dataset_id": "D",
        "enrollment_revision": profile["updated_at"],
        "selection": {"source": "library", "home": "epoch"},
        "authorize": lambda: None,
    }
    assert not repo.select_reading_bookmarks(**{**args, "enrollment_revision": "stale"})
    assert repo.select_reading_bookmarks(**args)
    assert not repo.select_reading_bookmarks(**{**args, "selection": {"home": "other"}})
    current = repo.get_sync_v2_profile_state(**scope)
    assert current["updated_at"] == profile["updated_at"]
    assert current["dataset_cursors"] == {"D": 3}
    assert current["dry_run_metadata"]["domains"] == ["notes.note"]
    assert current["dry_run_metadata"][FEATURE] == args["selection"]


def test_profile_default_is_not_accepted_as_an_advertised_encryption_policy():
    from tldw_chatbook.tldw_api.sync_schemas import SyncV2ProfileResponse
    from tldw_chatbook.Sync_Interop.reading_control import _profile_dict

    body = profile()
    del body["dataset"]["encryption_policy"]
    parsed = SyncV2ProfileResponse.model_validate(body)
    assert "encryption_policy" not in _profile_dict(parsed)["dataset"]


@pytest.mark.asyncio
async def test_policy_denial_and_a_late_source_switch_stop_before_contacting_home(
    tmp_path, monkeypatch
):
    from contextlib import nullcontext
    from tldw_chatbook.Backup_Recovery import activation
    from tldw_chatbook.Sync_Interop.reading_control import ReadingSyncControl
    from tldw_chatbook.runtime_policy import bootstrap
    from tldw_chatbook.runtime_policy.server_event_scope import (
        event_principal_id_from_active_context,
    )

    context = SimpleNamespace(
        active_server_id="home",
        auth_method="api_key",
        auth_token="synthetic-only",
        base_url="https://example.org",
        credential_source="test",
        target=SimpleNamespace(authority_scope_id=str(uuid4())),
    )
    runtime = SimpleNamespace(
        active_source="server",
        active_server_id="home",
        server_reachability="reachable",
        server_auth_state="authenticated",
    )
    repo = SyncStateRepository(tmp_path / "enrollment.db")
    repo.set_sync_v2_profile_state(
        server_profile_id="home",
        authenticated_principal_id=event_principal_id_from_active_context(context),
        workspace_scope=None,
        profile_mode="local_first_sync",
        device_id="A",
        dataset_id="original",
        dry_run_metadata={
            "enrollment_only": True,
            "encryption_policy": "server_trusted_v1",
        },
    )
    db = tmp_path / "collections.db"
    db.touch()
    policy_calls, scopes, clients = [], [], []

    def deny(action):
        policy_calls.append(action)
        raise PermissionError("disabled")

    monkeypatch.setattr(
        bootstrap, "build_runtime_api_client", lambda **kw: clients.append(kw)
    )
    monkeypatch.setattr(activation, "replacement_data_identity", lambda: None)

    def admission(owners, path):
        scopes.append((owners, path))
        return nullcontext(True)

    monkeypatch.setattr(activation, "execution_scope", admission)
    app = SimpleNamespace(
        sync_state_repository=repo,
        runtime_policy=SimpleNamespace(snapshot=lambda: (runtime, 1)),
        workspace_registry_service=SimpleNamespace(get_active_workspace=lambda: None),
        server_context_provider=SimpleNamespace(get_active_context=lambda: context),
        collections_capture_repository=SimpleNamespace(
            authority_key="local", db=SimpleNamespace(db_path=db, is_memory_db=False)
        ),
        manual_sync_control_service=SimpleNamespace(
            _producer_lifetime=SimpleNamespace(operation=nullcontext)
        ),
        server_sync_service=SimpleNamespace(_enforce=deny),
    )
    control = ReadingSyncControl(app)
    action = control.capture()
    with pytest.raises(PermissionError):
        await control.perform(action)
    assert policy_calls == ["sync.v2.dry_run.server"]
    assert scopes == [
        (("config", "runtime.sync_state", "db.library_collections"), db),
        (("config", "runtime.sync_state"), repo.db_path),
    ]
    context.base_url = "https://other.example.org"
    with pytest.raises(ReadingUnavailable, match="changed"):
        await control.perform(action)
    assert clients == []
