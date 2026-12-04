"""Opt-in child pytest host; original AuthNZ fixture owns the isolated database."""

from __future__ import annotations

import asyncio
import json
import os
import select
import socket
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pytest
import uvicorn

pytest_plugins = ["tldw_Server_API.tests.AuthNZ.conftest"]


def _inspect_owner(command):
    from tldw_Server_API.app.core.Sync.v2.factory import sync_v2_service_for_user
    from tldw_Server_API.app.core.Sync.v2.models import SyncDatasetCreate

    service = sync_v2_service_for_user(command["user_id"])
    dataset = service.store.get_dataset(command["dataset_id"])
    assert dataset.owner_user_id == command["user_id"]
    if command["operation"] == "archive":
        values = asdict(dataset)
        values.pop("created_at")
        values.pop("updated_at")
        values["archived_at"] = "2026-10-06T12:00:00+00:00"
        dataset = service.store.enroll_dataset(SyncDatasetCreate(**values))
    elif command["operation"] == "relay":
        profile = dataset.metadata["personal_context"]["profile_id"]
        for _attempt in range(6):
            result = service.personal_context_relay.relay_profile(
                user_id=command["user_id"], profile_id=profile, dataset_id=dataset.dataset_id,
                after_server_cursor=None, wall_time_ms=500,
            )
            if result.continuation == "complete":
                break
        else:
            pytest.fail("Peer did not publish the test profile history.")
    else:
        assert command["operation"] == "inspect"
    state = dataset.metadata["personal_context"]
    retained = service.store.db.execute(
        """SELECT COUNT(*) AS payload_count FROM sync_envelopes
           WHERE dataset_id = ? AND domain LIKE 'personal_context.%'
             AND domain <> 'personal_context.purge'
             AND (payload_size_bytes > 0 OR COALESCE(length(payload_ciphertext), 0) > 0
                  OR COALESCE(payload_json, '{}') <> '{}' OR COALESCE(payload_clear_json, '{}') <> '{}')""",
        (dataset.dataset_id,),
    ).rows[0]["payload_count"]
    return {
        "archived": dataset.archived_at is not None,
        "ongoing_sync_version": state.get("ongoing_sync_version", 0),
        "retained_profile_payloads": retained,
        "signed_purge_history_shredded": state.get("signed_purge_fence", {}).get(
            "history_shredded", False
        ),
        "acknowledgments": asdict(
            service.store.list_device_acknowledgments(
                dataset.dataset_id, command["device_id"]
            )
        ),
    }


def test_serve_peer(isolated_test_environment, monkeypatch):
    """Serve real TCP on the same loop as the fixture-owned app and AuthNZ pool."""
    if os.environ.get("TLDW_PURGE_INTEROP_CHILD") != "1":
        pytest.skip("Personal Context purge peer host is child-process only")
    from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import (
        get_audit_service_for_user,
    )
    from tldw_Server_API.app.api.v1.API_Deps.personalization_deps import (
        get_personalization_db_for_user,
        get_usage_event_logger,
    )
    from tldw_Server_API.app.api.v1.router_groups.content import (
        iter_content_router_specs,
    )
    from tldw_Server_API.app.api.v1.router_groups.core import iter_core_router_specs
    from tldw_Server_API.app.api.v1.router_registry import register_router_specs
    from tldw_Server_API.app.core.DB_Management.backends.factory import (
        reset_managed_sqlite_backends,
    )
    from tldw_Server_API.app.core.Sync.v2 import factory
    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.services import admin_system_ops_service

    client, database_name = isolated_test_environment
    assert client.app is app
    app.dependency_overrides.pop(get_personalization_db_for_user, None)
    assert set(app.dependency_overrides).issubset(
        {
            get_audit_service_for_user,
            get_usage_event_logger,
        }
    ), "the peer must not override authentication or purge owners"
    register_router_specs(
        app,
        [
            spec
            for spec in [*iter_core_router_specs(), *iter_content_router_specs()]
            if spec.route_key in {"sync", "personal-context"}
        ],
    )
    control = Path(os.environ["TLDW_PURGE_INTEROP_CONTROL"])
    monkeypatch.setattr(
        admin_system_ops_service, "_STORE_PATH", control / "system_ops.json"
    )
    server = uvicorn.Server(
        uvicorn.Config(app, lifespan="off", access_log=False, log_level="warning")
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        future = client.portal.start_task_soon(server.serve, [listener])

        async def ready():
            async with asyncio.timeout(20):
                while not server.started:
                    if future.done():
                        future.result()
                        raise RuntimeError("peer exited before readiness")
                    await asyncio.sleep(0.01)

        try:
            client.portal.call(ready)
            (control / "ready.json").write_text(
                json.dumps(
                    {
                        "url": f"http://127.0.0.1:{port}",
                        "database_name": database_name,
                        "sync_source": str(Path(factory.__file__).resolve()),
                    }
                ),
                encoding="utf-8",
            )
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if not select.select([sys.stdin], [], [], 0.1)[0]:
                    continue
                line = sys.stdin.readline(16_384)
                if not line:
                    break
                command = json.loads(line)
                if command["operation"] == "stop":
                    break
                result = _inspect_owner(command)
                (control / "result.json").write_text(
                    json.dumps({"request_id": command["request_id"], **result}),
                    encoding="utf-8",
                )
            else:
                pytest.fail("peer control lifetime exceeded")
        finally:
            server.should_exit = True
            try:
                future.result(timeout=30)
            finally:
                # Never close native handles while the HTTP task may still use them.
                if future.done():
                    try:
                        reset_managed_sqlite_backends()
                    finally:
                        for cached in (
                            factory._sync_v2_store_for_user,
                            factory._chacha_notes_db_for_user,
                            factory._sync_v2_blob_store_for_user,
                            factory._personal_context_service_for_user,
                        ):
                            cached.cache_clear()
