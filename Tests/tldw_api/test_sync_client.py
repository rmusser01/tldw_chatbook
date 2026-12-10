from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from tldw_chatbook.tldw_api import (
    ClientChangesPayload,
    ServerChangesResponse,
    SyncLogEntry,
    SyncOperation,
    SyncSendEntity,
    SyncSendLogEntry,
    SyncV2AttachmentUploadRequest,
    SyncV2AttachmentUploadResponse,
    SyncV2CapabilitiesResponse,
    SyncV2ConflictRecord,
    SyncV2ConflictResolveRequest,
    SyncV2DatasetEnrollRequest,
    SyncV2DeviceRegisterRequest,
    SyncV2Envelope,
    SyncV2KeyRecoveryBundleRequest,
    SyncV2KeyRecoveryBundleListResponse,
    SyncV2KeyRecoveryBundleRecord,
    SyncV2KeyRecoveryBundleResponse,
    SyncV2PullResponse,
    SyncV2PushRequest,
    SyncV2PushResponse,
    SyncV2RestoreManifestResponse,
    TLDWAPIClient,
)


def _change() -> SyncSendLogEntry:
    return SyncSendLogEntry(
        change_id=12,
        entity=SyncSendEntity.MEDIA,
        entity_uuid="media-uuid-1",
        operation=SyncOperation.UPDATE,
        timestamp="2026-04-25T12:00:00Z",
        client_id="chatbook-client-1",
        version=3,
        payload='{"uuid":"media-uuid-1","title":"Updated"}',
    )


@pytest.mark.asyncio
async def test_sync_client_routes_send_and_get_changes(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        side_effect=[
            {"status": "success"},
            {
                "changes": [
                    {
                        "change_id": 33,
                        "entity": "Keywords",
                        "entity_uuid": "keyword-uuid-1",
                        "operation": "create",
                        "timestamp": "2026-04-25T12:01:00Z",
                        "server_timestamp": "2026-04-25T12:01:01Z",
                        "client_id": "server-client",
                        "version": 1,
                        "payload": '{"uuid":"keyword-uuid-1","keyword":"paper"}',
                    }
                ],
                "latest_change_id": 33,
            },
        ]
    )
    monkeypatch.setattr(client, "_request", mocked)

    sent = await client.send_sync_changes(
        ClientChangesPayload(
            client_id="chatbook-client-1",
            changes=[_change()],
            last_processed_server_id=30,
        )
    )
    pulled = await client.get_sync_changes(
        client_id="chatbook-client-1", since_change_id=30
    )

    assert sent == {"status": "success"}
    assert mocked.await_args_list[0].args[:2] == ("POST", "/api/v1/sync/send")
    assert mocked.await_args_list[0].kwargs["json_data"] == {
        "client_id": "chatbook-client-1",
        "changes": [
            {
                "change_id": 12,
                "entity": "Media",
                "entity_uuid": "media-uuid-1",
                "operation": "update",
                "timestamp": "2026-04-25T12:00:00Z",
                "client_id": "chatbook-client-1",
                "version": 3,
                "payload": '{"uuid":"media-uuid-1","title":"Updated"}',
            }
        ],
        "last_processed_server_id": 30,
    }
    assert mocked.await_args_list[1].args[:2] == ("GET", "/api/v1/sync/get")
    assert mocked.await_args_list[1].kwargs["params"] == {
        "client_id": "chatbook-client-1",
        "since_change_id": 30,
    }
    assert isinstance(pulled, ServerChangesResponse)
    assert isinstance(pulled.changes[0], SyncLogEntry)
    assert pulled.changes[0].entity == "Keywords"


def test_sync_v2_envelope_rejects_plaintext_private_payload():
    with pytest.raises(ValueError, match="payload_clear.body"):
        SyncV2Envelope(
            client_envelope_id="env-1",
            dataset_id="dataset-1",
            domain="notes",
            entity_id="note-1",
            operation="upsert",
            adapter_version=1,
            payload_clear={"body": "clear text should stay client-side"},
            payload_hash="sha256:payload",
        )


def test_sync_v2_attachment_upload_request_rejects_extra_fields():
    with pytest.raises(ValidationError, match="unexpected_field"):
        SyncV2AttachmentUploadRequest(
            dataset_id="dataset-1",
            domain="source_cache",
            entity_id="source-1",
            attachment_id="attachment-1",
            content_type="text/plain",
            size_bytes=128,
            payload_ciphertext="opaque-ciphertext",
            payload_hash="sha256:attachment",
            unexpected_field="typo",
        )


@pytest.mark.asyncio
async def test_sync_v2_client_routes_protocol_endpoints(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        side_effect=[
            {
                "protocol_version": "sync-v2-m1",
                "min_supported_protocol_version": "sync-v2-m1",
                "domains": ["notes.note", "chat.conversation", "chat.message"],
                "operations": {
                    "notes.note": ["upsert", "tombstone"],
                    "chat.message": ["append", "tombstone"],
                },
                "encryption_policies": [
                    "client_private_v1",
                    "server_trusted",
                    "shared_workspace_v1",
                ],
                "max_batch_size": 100,
                "max_envelope_payload_bytes": 262144,
                "max_attachment_bytes": 1048576,
            },
            {
                "device_id": "device-1",
                "server_capabilities": {
                    "protocol_version": "sync-v2-m1",
                    "min_supported_protocol_version": "sync-v2-m1",
                    "domains": ["notes.note"],
                    "operations": {"notes.note": ["upsert", "tombstone"]},
                    "encryption_policies": ["client_private_v1"],
                    "max_batch_size": 100,
                    "max_envelope_payload_bytes": 262144,
                    "max_attachment_bytes": 1048576,
                },
                "required_actions": [],
            },
            {
                "dataset_id": "dataset-1",
                "scope_type": "personal",
                "encryption_policy": "client_private_v1",
                "domains": ["notes"],
                "cursors": {"notes": "4"},
                "key_setup_required": False,
            },
            {
                "dataset_id": "dataset-1",
                "accepted": [],
                "rejected": [],
                "conflicts": [],
                "next_cursor": "5",
            },
            {
                "dataset_id": "dataset-1",
                "envelopes": [],
                "next_cursor": "6",
                "has_more": False,
            },
            {
                "datasets": [
                    {
                        "dataset_id": "dataset-1",
                        "scope_type": "personal",
                        "encryption_policy": "client_private_v1",
                        "domains": ["notes"],
                        "approximate_counts": {"notes": 1},
                        "byte_estimates": {"notes": 128},
                        "attachment_availability": {"available": 1},
                        "attachment_size_classes": {"small": 1},
                    }
                ],
                "devices": [],
                "generated_at": "2026-05-10T00:00:00Z",
            },
        ]
    )
    monkeypatch.setattr(client, "_request", mocked)

    capabilities = await client.get_sync_v2_capabilities()
    device = await client.register_sync_v2_device(
        SyncV2DeviceRegisterRequest(display_name="Laptop", supported_domains=["notes"])
    )
    dataset = await client.enroll_sync_v2_dataset(
        SyncV2DatasetEnrollRequest(device_id=device.device_id, domains=["notes"])
    )
    pushed = await client.push_sync_v2_envelopes(
        SyncV2PushRequest(
            dataset_id=dataset.dataset_id, device_id=device.device_id, envelopes=[]
        )
    )
    pulled = await client.pull_sync_v2_envelopes(
        dataset_id=dataset.dataset_id,
        device_id=device.device_id,
        cursor=pushed.next_cursor,
        domains=["notes"],
        page_size=10,
    )
    manifest = await client.get_sync_v2_restore_manifest(
        dataset_ids=[dataset.dataset_id], domains=["notes"]
    )

    assert isinstance(capabilities, SyncV2CapabilitiesResponse)
    assert device.device_id == "device-1"
    assert dataset.cursors == {"notes": "4"}
    assert isinstance(pushed, SyncV2PushResponse)
    assert isinstance(pulled, SyncV2PullResponse)
    assert isinstance(manifest, SyncV2RestoreManifestResponse)
    assert manifest.datasets[0].attachment_availability == {"available": 1}
    assert [call.args[:2] for call in mocked.await_args_list] == [
        ("GET", "/api/v1/sync/capabilities"),
        ("POST", "/api/v1/sync/devices/register"),
        ("POST", "/api/v1/sync/datasets/enroll"),
        ("POST", "/api/v1/sync/push"),
        ("GET", "/api/v1/sync/pull"),
        ("GET", "/api/v1/sync/restore-manifest"),
    ]
    assert mocked.await_args_list[4].kwargs["params"] == {
        "dataset_id": "dataset-1",
        "device_id": "device-1",
        "cursor": "5",
        "domain": ["notes"],
        "page_size": 10,
        "include_own_changes": False,
    }
    assert mocked.await_args_list[5].kwargs["params"] == {
        "dataset_id": ["dataset-1"],
        "domain": ["notes"],
    }


@pytest.mark.asyncio
async def test_sync_v2_capabilities_can_be_scoped_to_dataset(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "domains": [],
            "supported_adapter_versions": {},
            "writable_adapter_versions": {},
        }
    )
    monkeypatch.setattr(client, "_request", mocked)

    await client.get_sync_v2_capabilities(dataset_id="dataset-1")

    assert mocked.await_args.args[:2] == ("GET", "/api/v1/sync/capabilities")
    assert mocked.await_args.kwargs["params"] == {"dataset_id": "dataset-1"}


class _AttachmentUploadRequestDumpSpy:
    def __init__(self) -> None:
        self.dump_kwargs: dict[str, object] | None = None

    def model_dump(self, **kwargs) -> dict[str, object]:
        self.dump_kwargs = kwargs
        return {
            "dataset_id": "dataset-1",
            "domain": "source_cache",
            "entity_id": "source-1",
            "attachment_id": "attachment-1",
            "content_type": "text/plain",
            "size_bytes": 128,
            "payload_ciphertext": "opaque-ciphertext",
            "payload_hash": "sha256:attachment",
            "encryption_policy": "client_private_v1",
            "metadata": {"size_class": "small"},
        }


@pytest.mark.asyncio
async def test_sync_v2_client_uploads_encrypted_attachment_metadata(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "attachment_id": "attachment-1",
            "dataset_id": "dataset-1",
            "stored": False,
            "size_bytes": 128,
            "payload_hash": "sha256:attachment",
            "download_url": None,
            "expires_at": None,
        }
    )
    monkeypatch.setattr(client, "_request", mocked)

    request = SyncV2AttachmentUploadRequest(
        dataset_id="dataset-1",
        domain="source_cache",
        entity_id="source-1",
        attachment_id="attachment-1",
        content_type="text/plain",
        size_bytes=128,
        payload_ciphertext="opaque-ciphertext",
        payload_hash="sha256:attachment",
        metadata={"size_class": "small"},
    )

    response = await client.upload_sync_v2_attachment(request)

    assert isinstance(response, SyncV2AttachmentUploadResponse)
    assert response.attachment_id == "attachment-1"
    assert response.stored is False
    assert mocked.await_args.args[:2] == ("POST", "/api/v1/sync/attachments")
    assert mocked.await_args.kwargs["json_data"] == {
        "dataset_id": "dataset-1",
        "domain": "source_cache",
        "entity_id": "source-1",
        "attachment_id": "attachment-1",
        "content_type": "text/plain",
        "size_bytes": 128,
        "payload_ciphertext": "opaque-ciphertext",
        "payload_hash": "sha256:attachment",
        "encryption_policy": "client_private_v1",
        "metadata": {"size_class": "small"},
    }


@pytest.mark.asyncio
async def test_sync_v2_attachment_upload_omits_none_values_when_serializing(
    monkeypatch,
):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "attachment_id": "attachment-1",
            "dataset_id": "dataset-1",
            "stored": True,
            "size_bytes": 128,
            "payload_hash": "sha256:attachment",
        }
    )
    monkeypatch.setattr(client, "_request", mocked)
    request = _AttachmentUploadRequestDumpSpy()

    response = await client.upload_sync_v2_attachment(request)

    assert isinstance(response, SyncV2AttachmentUploadResponse)
    assert request.dump_kwargs == {"mode": "json", "exclude_none": True}
    assert mocked.await_args.args[:2] == ("POST", "/api/v1/sync/attachments")


@pytest.mark.asyncio
async def test_sync_v2_client_stores_recovery_bundle_metadata(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "key_record_id": "key-record-1",
            "dataset_id": "dataset-1",
            "device_id": "device-1",
            "key_purpose": "dataset_recovery",
            "recovery_hint": "personal laptop",
            "created_at": "2026-05-10T00:00:00Z",
        }
    )
    monkeypatch.setattr(client, "_request", mocked)

    response = await client.store_sync_v2_key_recovery_bundle(
        SyncV2KeyRecoveryBundleRequest(
            dataset_id="dataset-1",
            device_id="device-1",
            wrapped_key_blob="wrapped",
            kdf_metadata={"algorithm": "scrypt"},
            recovery_hint="personal laptop",
        )
    )

    assert isinstance(response, SyncV2KeyRecoveryBundleResponse)
    assert response.key_record_id == "key-record-1"
    assert mocked.await_args.args[:2] == ("POST", "/api/v1/sync/keys/recovery-bundle")
    assert mocked.await_args.kwargs["json_data"] == {
        "dataset_id": "dataset-1",
        "device_id": "device-1",
        "key_purpose": "dataset_recovery",
        "wrapped_key_blob": "wrapped",
        "kdf_metadata": {"algorithm": "scrypt"},
        "recovery_hint": "personal laptop",
        "rotation_of_key_record_id": None,
    }


@pytest.mark.asyncio
async def test_sync_v2_client_lists_recovery_bundle_records(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "dataset_id": "dataset-1",
            "key_records": [
                {
                    "key_record_id": "key-record-1",
                    "dataset_id": "dataset-1",
                    "device_id": "device-1",
                    "key_purpose": "dataset_recovery",
                    "wrapped_key_blob": "wrapped:opaque-key",
                    "kdf_metadata": {"algorithm": "scrypt", "salt": "opaque-salt"},
                    "recovery_hint": "laptop",
                    "rotation_of_key_record_id": None,
                    "created_at": "2026-05-10T00:00:00Z",
                    "revoked_at": None,
                }
            ],
        }
    )
    monkeypatch.setattr(client, "_request", mocked)

    response = await client.list_sync_v2_key_recovery_bundles(
        dataset_id="dataset-1",
        device_id="device-1",
        key_purpose="dataset_recovery",
    )

    assert isinstance(response, SyncV2KeyRecoveryBundleListResponse)
    assert isinstance(response.key_records[0], SyncV2KeyRecoveryBundleRecord)
    assert response.key_records[0].wrapped_key_blob == "wrapped:opaque-key"
    assert response.key_records[0].kdf_metadata == {
        "algorithm": "scrypt",
        "salt": "opaque-salt",
    }
    assert mocked.await_args.args[:2] == ("GET", "/api/v1/sync/keys/recovery-bundle")
    assert mocked.await_args.kwargs["params"] == {
        "dataset_id": "dataset-1",
        "device_id": "device-1",
        "key_purpose": "dataset_recovery",
    }


@pytest.mark.asyncio
async def test_sync_v2_client_lists_and_resolves_conflicts(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    conflict_payload = {
        "conflict_id": "conflict-1",
        "dataset_id": "dataset-1",
        "domain": "notes",
        "entity_id": "note-1",
        "conflict_type": "encrypted_content_edit",
        "status": "unresolved",
        "server_sequence": 12,
    }
    resolved_payload = {**conflict_payload, "status": "resolved"}
    mocked = AsyncMock(side_effect=[[conflict_payload], resolved_payload])
    monkeypatch.setattr(client, "_request", mocked)

    conflicts = await client.list_sync_v2_conflicts(
        dataset_id="dataset-1", status="unresolved"
    )
    resolved = await client.resolve_sync_v2_conflict(
        "conflict-1",
        SyncV2ConflictResolveRequest(
            conflict_id="conflict-1",
            action="accept_remote",
            resolved_by_device_id="device-1",
        ),
    )

    assert isinstance(conflicts[0], SyncV2ConflictRecord)
    assert conflicts[0].conflict_id == "conflict-1"
    assert resolved.status == "resolved"
    assert mocked.await_args_list[0].args[:2] == ("GET", "/api/v1/sync/conflicts")
    assert mocked.await_args_list[0].kwargs["params"] == {
        "dataset_id": "dataset-1",
        "status": "unresolved",
    }
    assert mocked.await_args_list[1].args[:2] == (
        "POST",
        "/api/v1/sync/conflicts/conflict-1/resolve",
    )
    assert mocked.await_args_list[1].kwargs["json_data"] == {
        "conflict_id": "conflict-1",
        "action": "accept_remote",
        "resolution_envelope": None,
        "resolved_by_device_id": "device-1",
        "notes": None,
    }


@pytest.mark.asyncio
async def test_sync_v2_notes_conflicts_page_is_scoped_to_domain_and_device(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    wire = dict(
        conflict_id="conflict",
        dataset_id="dataset",
        domain="notes.note",
        object_id="note",
        conflict_type="encrypted_content_edit",
        server_cursor=2,
    )
    request = AsyncMock(return_value=[wire])
    monkeypatch.setattr(client, "_request", request)
    conflicts = await client.list_sync_v2_conflicts(
        dataset_id="dataset",
        device_id="device",
        domain="notes.note",
        status="unresolved",
        offset=20,
        limit=20,
    )
    assert [(item.entity_id, item.server_sequence) for item in conflicts] == [
        ("note", 2)
    ]
    request.assert_awaited_once_with(
        "GET",
        "/api/v1/sync/conflicts",
        params={
            "dataset_id": "dataset",
            "status": "unresolved",
            "device_id": "device",
            "domain": "notes.note",
            "offset": 20,
            "limit": 20,
        },
    )
    with pytest.raises(ValueError):
        await client.list_sync_v2_conflicts(dataset_id="dataset", limit=21)
    assert request.await_count == 1


@pytest.mark.asyncio
async def test_sync_v2_client_bootstraps_profile(monkeypatch):
    from tldw_chatbook.tldw_api import (
        SyncV2ProfileBootstrapRequest,
        SyncV2ProfileBootstrapResponse,
    )

    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "created": True,
            "profile_bootstrapped": True,
            "user_id": "user_123",
            "active_dataset_id": "ds_1",
            "device": {"device_id": "dev_1", "registered": True},
            "dataset": {
                "dataset_id": "ds_1",
                "scope": "personal",
                "default_personal": True,
            },
            "server_cursor": 0,
            "capabilities": {"protocol_version": "sync-v2-m1"},
        }
    )
    monkeypatch.setattr(client, "_request", mocked)

    resp = await client.bootstrap_sync_v2_profile(
        SyncV2ProfileBootstrapRequest(device_name="Test Device")
    )

    assert isinstance(resp, SyncV2ProfileBootstrapResponse)
    assert resp.device.device_id == "dev_1"
    assert resp.dataset.dataset_id == "ds_1"
    assert mocked.await_args_list[0].args[:2] == (
        "POST",
        "/api/v1/sync/profile/bootstrap",
    )
    assert mocked.await_args_list[0].kwargs["json_data"]["mode"] == "offline_sync"


@pytest.mark.asyncio
async def test_sync_v2_client_sends_notes_organization_adapter_versions(monkeypatch):
    from tldw_chatbook.tldw_api import SyncV2ProfileBootstrapRequest

    organization_domains = [
        "notes.keyword",
        "notes.keyword_link",
        "notes.keyword_collection",
        "notes.keyword_collection_link",
        "notes.folder",
        "notes.folder_link",
    ]
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "created": True,
            "profile_bootstrapped": True,
            "user_id": "user_123",
            "active_dataset_id": "ds_1",
            "device": {"device_id": "dev_1", "registered": True},
            "dataset": {
                "dataset_id": "ds_1",
                "scope": "personal",
                "default_personal": True,
                "domains": [
                    "notes.note",
                    "chat.conversation",
                    *organization_domains,
                ],
                "encryption_policy": "server_trusted_v1",
                "notes_organization": {
                    "state": "initializing",
                    "captured_count": 0,
                    "expected_count": 0,
                    "error_code": None,
                },
            },
            "server_cursor": 0,
            "capabilities": {"protocol_version": "sync-v2-m1"},
        }
    )
    monkeypatch.setattr(client, "_request", mocked)

    await client.bootstrap_sync_v2_profile(
        SyncV2ProfileBootstrapRequest(
            device_name="Test Device",
            requested_domains=[
                "notes.note",
                "chat.conversation",
                *organization_domains,
            ],
            supported_adapter_versions={
                domain: [1]
                for domain in [
                    "notes.note",
                    "chat.conversation",
                    *organization_domains,
                ]
            },
        )
    )

    payload = mocked.await_args.kwargs["json_data"]
    assert payload["supported_adapter_versions"] == {
        domain: [1]
        for domain in ["notes.note", "chat.conversation", *organization_domains]
    }
    assert "encryption_policy" not in payload


@pytest.mark.asyncio
async def test_sync_v2_client_gets_profile(monkeypatch):
    from tldw_chatbook.tldw_api import SyncV2ProfileResponse

    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "profile_bootstrapped": False,
            "user_id": "user_123",
            "server_cursor": 0,
        }
    )
    monkeypatch.setattr(client, "_request", mocked)

    resp = await client.get_sync_v2_profile(device_id="dev_1")

    assert isinstance(resp, SyncV2ProfileResponse)
    assert resp.profile_bootstrapped is False
    assert mocked.await_args_list[0].args[:2] == ("GET", "/api/v1/sync/profile")
    assert mocked.await_args_list[0].kwargs["params"]["device_id"] == "dev_1"


@pytest.mark.asyncio
async def test_sync_v2_client_gets_profile_without_device_id(monkeypatch):
    from tldw_chatbook.tldw_api import SyncV2ProfileResponse

    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "profile_bootstrapped": False,
            "user_id": "user_123",
            "server_cursor": 0,
        }
    )
    monkeypatch.setattr(client, "_request", mocked)

    resp = await client.get_sync_v2_profile()

    assert isinstance(resp, SyncV2ProfileResponse)
    # No device_id known yet -> must NOT send a literal empty device_id query param.
    assert mocked.await_args_list[0].kwargs["params"] is None


@pytest.mark.asyncio
async def test_pull_sync_v2_omits_none_query_params(monkeypatch):
    client = TLDWAPIClient("http://localhost:8000")
    mocked = AsyncMock(
        return_value={
            "dataset_id": "ds_1",
            "envelopes": [],
            "next_cursor": None,
            "has_more": False,
        }
    )
    monkeypatch.setattr(client, "_request", mocked)

    await client.pull_sync_v2_envelopes(
        dataset_id="ds_1", device_id="dev_1", cursor="0", domains=["notes.note"]
    )

    params = mocked.await_args_list[0].kwargs["params"]
    assert "page_size" not in params  # None must be omitted, not sent as empty string
    assert params["cursor"] == "0"
    assert params["domain"] == ["notes.note"]
    assert params["include_own_changes"] is False
    assert params["dataset_id"] == "ds_1"


def _notes_capture_page():
    return {
        "dataset_id": "ds",
        "device_id": "dev",
        "through_server_cursor": 17,
        "counts": {
            "captured": 1,
            "projected": 0,
            "held": 0,
            "divergent": 0,
            "trashed": 1,
        },
        "next_after_note_id": None,
        "scan_complete": True,
    }


@pytest.mark.asyncio
async def test_first_link_capture_posts_bounded_page_and_returns_typed_counts(
    monkeypatch,
):
    client = TLDWAPIClient("http://example.test")
    transport = AsyncMock(return_value=_notes_capture_page())
    monkeypatch.setattr(client, "_request", transport)
    result = await client.capture_sync_v2_notes_first_link(
        dataset_id="ds", device_id="dev"
    )
    from tldw_chatbook.tldw_api import SyncV2NotesFirstLinkCapturePage

    assert isinstance(result, SyncV2NotesFirstLinkCapturePage)
    assert result.counts.total == 1 and result.counts.trashed == 1
    transport.assert_awaited_once_with(
        "POST",
        "/api/v1/sync/notes/first-link-capture",
        params={"include_retired_cursor": True},
        json_data={"dataset_id": "ds", "device_id": "dev", "limit": 50},
    )
    # Product Note IDs are opaque: the server's collation determines keyset order.
    transport.return_value = dict(
        _notes_capture_page(), next_after_note_id="Beta", scan_complete=False
    )
    result = await client.capture_sync_v2_notes_first_link(
        dataset_id="ds", device_id="dev", after_note_id="alpha", limit=1
    )
    assert result.next_after_note_id == "Beta"
    assert transport.await_args.kwargs["json_data"]["after_note_id"] == "alpha"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        {"dataset_id": "another"},
        {"device_id": "other"},
        {"next_after_note_id": "repeated", "scan_complete": False},
        {"next_after_note_id": "unexpected"},
        {"scan_complete": False},
        {"counts": {"captured": 2}},
        {"counts": {"trashed": 2}},
        {"counts": {"held": False}},
        {"counts": {"captured": -1}},
        {
            "counts": {"captured": 0, "trashed": 0},
            "next_after_note_id": "next",
            "scan_complete": False,
        },
    ],
)
async def test_first_link_capture_rejects_malformed_or_wrong_scope_reply(
    monkeypatch, invalid
):
    page = _notes_capture_page()
    if "counts" in invalid:
        page["counts"].update(invalid["counts"])
    page.update({key: value for key, value in invalid.items() if key != "counts"})
    client = TLDWAPIClient("http://example.test")
    monkeypatch.setattr(client, "_request", AsyncMock(return_value=page))
    with pytest.raises(ValueError):
        await client.capture_sync_v2_notes_first_link(
            dataset_id="ds", device_id="dev", after_note_id="repeated", limit=1
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        {"dataset_id": ""},
        {"device_id": ""},
        {"after_note_id": ""},
        {"after_note_id": 5},
        {"limit": 0},
        {"limit": 101},
        {"limit": True},
        {"limit": "1"},
    ],
)
async def test_first_link_capture_validates_before_side_effect(monkeypatch, invalid):
    client = TLDWAPIClient("http://example.test")
    transport = AsyncMock()
    monkeypatch.setattr(client, "_request", transport)
    with pytest.raises(ValueError):
        await client.capture_sync_v2_notes_first_link(
            **({"dataset_id": "ds", "device_id": "dev"} | invalid)
        )
    transport.assert_not_awaited()
