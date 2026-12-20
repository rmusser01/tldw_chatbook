"""Persist a personal enrollment with a disconnected test transport."""

from contextlib import nullcontext
from types import SimpleNamespace
from uuid import uuid4

from tldw_chatbook.Backup_Recovery import activation
from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,
)
from tldw_chatbook.Sync_Interop import reading_control
from tldw_chatbook.Sync_Interop.reading_control import ReadingSyncControl
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository


def enrolled_library(tmp_path, monkeypatch):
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
    scope = dict(
        server_profile_id="home",
        workspace_scope=None,
        authenticated_principal_id=event_principal_id_from_active_context(context),
    )
    profile = repo.set_sync_v2_profile_state(
        **scope,
        profile_mode="local_first_sync",
        device_id="A",
        dataset_id="original",
        dry_run_metadata={
            "enrollment_only": True,
            "encryption_policy": "server_trusted_v1",
            "automatic_chat": "unrelated",
        },
        dataset_cursors={"original": 42},
    )

    def db(name):
        path = tmp_path / name
        path.touch()
        return SimpleNamespace(db_path=path, is_memory_db=False)

    app = SimpleNamespace(
        sync_state_repository=repo,
        runtime_policy=SimpleNamespace(snapshot=lambda: (runtime, 1)),
        workspace_registry_service=SimpleNamespace(
            get_active_workspace=lambda: None, db=db("workspaces")
        ),
        server_context_provider=SimpleNamespace(get_active_context=lambda: context),
        manual_sync_control_service=SimpleNamespace(
            _producer_lifetime=SimpleNamespace(operation=nullcontext)
        ),
        server_sync_service=SimpleNamespace(_enforce=lambda action: None),
        chachanotes_db=db("chat"),
    )
    control = app.reading_bookmark_sync = ReadingSyncControl(app)
    monkeypatch.setattr(activation, "replacement_data_identity", lambda: None)
    monkeypatch.setattr(
        activation, "execution_scope", lambda owners, path: nullcontext(True)
    )
    # The disconnected transport never opens a TLS connection or a user config.
    monkeypatch.setattr(
        "tldw_chatbook.runtime_policy.bootstrap.httpx_verify", lambda: True
    )
    attempts = []

    async def offline(client, *, feature, **kwargs):
        attempts.append(feature)
        raise OSError("private connection failure")

    monkeypatch.setattr(reading_control, "remote_target", offline)

    def read():
        current = repo.get_sync_v2_profile_state(**scope)
        assert current["updated_at"] == profile["updated_at"]
        assert current["dataset_cursors"] == {"original": 42}
        assert current["dry_run_metadata"]["automatic_chat"] == "unrelated"
        return current["dry_run_metadata"]

    return SimpleNamespace(
        control=control,
        app=app,
        read=read,
        db=db,
        attempts=attempts,
        runtime=runtime,
        context=context,
    )
