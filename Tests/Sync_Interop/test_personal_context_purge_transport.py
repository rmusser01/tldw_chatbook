"""Adversarial tests for the receive-only, non-destructive purge boundary."""

from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import importlib
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from tldw_profile_core.canonical import canonical_json_bytes

from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,
)
from tldw_chatbook.runtime_policy.types import RuntimeSourceState
from tldw_chatbook.Sync_Interop.personal_context_adapter import (
    PersonalContextSyncAdapter,
)
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.tldw_api import TLDWAPIClient, sync_schemas

FIXTURE = json.loads(
    (
        Path(__file__).parent
        / "fixtures"
        / "personal_context_purge_server_d47a545c4b.json"
    ).read_text()
)
KEY = base64.b64decode(FIXTURE["test_integrity_key_base64"])
APPLIED_AT = "2026-09-26T20:00:00+00:00"


def _types():
    name = "tldw_chatbook.Personal_Context.purge_models"
    assert importlib.util.find_spec(name) is not None, (
        "immutable purge receipt models are missing"
    )
    assert hasattr(sync_schemas, "PersonalContextPurgeWireEnvelope"), (
        "strict purge wire model is missing"
    )
    return importlib.import_module(name)


def _binding(tmp_path, *, principal=None, generation=0):
    models = _types()
    return models.PersonalContextPurgeBinding(
        owner=models.PersonalContextOwner(
            canonical_db_path=str(tmp_path / "personal-context.db"),
            profile_id="profile-1",
        ),
        server_profile_id="server-a",
        authenticated_principal_id=principal,
        authority_id="tldw-server",
        dataset_id="dataset-a",
        device_id="device-a",
        profile_id="profile-1",
        integrity_key_id=FIXTURE["integrity_key_id"],
        key_record_id="linked-key-a",
        linked_generation=generation,
    )


def _envelope():
    return copy.deepcopy(FIXTURE["response"]["envelopes"][0])


def _sign(envelope):
    canonical = canonical_json_bytes(envelope["payload"])
    envelope["payload_hash"] = (
        "hmac-sha256-v1:" + hmac.new(KEY, canonical, hashlib.sha256).hexdigest()
    )
    envelope["payload_size_bytes"] = len(canonical)


def _validate(envelope, binding):
    _types()
    wire = sync_schemas.PersonalContextPurgeWireEnvelope.model_validate(envelope)
    adapter = PersonalContextSyncAdapter(
        integrity_key=KEY, integrity_key_id=FIXTURE["integrity_key_id"]
    )
    assert hasattr(adapter, "validate_purge_barrier"), (
        "non-destructive barrier validator is missing"
    )
    return adapter.validate_purge_barrier(wire, binding=binding)


def _client(handler):
    client = TLDWAPIClient("https://server.example", token="disposable-api-key")
    client._client = httpx.AsyncClient(
        base_url=client.base_url,
        headers={"X-API-KEY": client.token},
        transport=httpx.MockTransport(handler),
    )
    return client


def _transport(tmp_path, handler):
    client = _client(handler)
    context = SimpleNamespace(
        active_server_id="server-a",
        base_url=client.base_url,
        auth_method="api_key",
        auth_token=client.token,
        credential_source="keyring",
        server_headers={"X-API-KEY": client.token},
    )
    provider = SimpleNamespace(context=context, revision=1)
    provider.runtime_context = SimpleNamespace(
        snapshot=lambda: (
            RuntimeSourceState(
                active_source="server",
                active_server_id=provider.context.active_server_id,
                server_configured=True,
                server_auth_state="authenticated",
            ),
            provider.revision,
        )
    )
    provider.get_active_context = lambda: provider.context
    provider.build_client = lambda: client
    binding = _binding(
        tmp_path, principal=event_principal_id_from_active_context(context)
    )
    repository = SyncStateRepository(tmp_path / "sync.db")
    link = {
        "server_profile_id": binding.server_profile_id,
        "authenticated_principal_id": binding.authenticated_principal_id,
        "state": "complete",
        "device_id": binding.device_id,
        "dataset_id": binding.dataset_id,
        "authority_id": binding.authority_id,
        "profile_id": binding.profile_id,
        "integrity_key_id": binding.integrity_key_id,
        "key_record_id": binding.key_record_id,
        "purge_generation": binding.linked_generation,
        "bootstrap_cursor": "linked-baseline",
        "plan_id": "plan-a",
        "rebaseline_version": 1,
        "attention_code": None,
        "sync_transport_cursor": "91",
    }
    repository.set_personal_context_link_state(**link)
    service = ServerSyncService.from_server_context_provider(
        provider, state_repository=repository
    )
    return service, client, provider, repository, binding, link


def _ack_response(request):
    body = json.loads(request.content)
    ack = body["domain_acks"][0]
    return {
        "dataset_id": body["dataset_id"],
        "device_id": body["device_id"],
        "domain_acks": {
            ack["domain"]: {
                **ack,
                "dataset_id": body["dataset_id"],
                "device_id": body["device_id"],
                "updated_at": APPLIED_AT,
            }
        },
        "blob_acks": [],
        "version_acks": [],
        "blob_id_acks": [],
    }


def test_real_home_barrier_survives_model_roundtrip(tmp_path):
    receipt = _validate(_envelope(), _binding(tmp_path))
    assert receipt.envelope_id == FIXTURE["response"]["envelopes"][0]["envelope_id"]
    assert receipt.envelope_id != receipt.client_envelope_id
    assert receipt.server_cursor == 1
    assert receipt.batch_size == 1
    assert receipt == _validate(_envelope(), receipt.binding)
    assert "payload" not in receipt.__dataclass_fields__
    with pytest.raises(FrozenInstanceError):
        receipt.purge_generation = 9


BAD_ENVELOPES = [
    ("envelope_id", None),
    ("envelope_id", ""),
    ("device_id", "device-a"),
    ("domain", "personal_context.record"),
    ("dataset_id", "other"),
    ("object_id", "other"),
    ("entity_id", "other"),
    ("parent_id", "other"),
    ("schema_version", 2),
    ("adapter_version", 2),
    ("entity_version", 2),
    ("server_cursor", None),
    ("server_cursor", 0),
    ("server_sequence", 2),
    ("operation", "upsert"),
    ("deleted", False),
    ("apply_status", "pending"),
    ("applied_at", None),
    ("payload_hash", "hmac-sha256-v1:" + "0" * 64),
    ("encryption_policy", "client_private_v1"),
    ("payload_ciphertext", "opaque"),
    ("payload_size_bytes", 1),
    ("payload_clear", {"profile_id": "other"}),
    ("routing_metadata.integrity_key_id", "other"),
    ("routing_metadata.profile_id", "other"),
    ("routing_metadata.purge_generation", 2),
    ("routing_metadata.personal_context_authority.role", "client_ingress"),
    ("routing_metadata.personal_context_authority.publication_batch_id", None),
    ("routing_metadata.personal_context_authority.batch_ordinal", 1),
    ("authority", {"role": "client_ingress"}),
    ("payload.schema_version", True),
    ("payload.profile_id", "other"),
    ("payload.purge_generation", 0),
    ("payload.extra", "not-a-control-body"),
    ("payload.profile_id", "x" * 17000),
]


def _change(data, path, value):
    parts = path.split(".")
    for part in parts[:-1]:
        data = data[part]
    data[parts[-1]] = value


@pytest.mark.parametrize("path,value", BAD_ENVELOPES, ids=[p for p, _ in BAD_ENVELOPES])
def test_invalid_barrier_never_calls_owner(tmp_path, path, value, monkeypatch):
    binding = _binding(tmp_path)
    body = _envelope()
    _change(body, path, value)
    if path.startswith("payload."):
        _sign(body)  # Even a valid content HMAC cannot authorize malformed identity.
    owner = Mock(
        side_effect=AssertionError("validation must not invoke apply/destruction")
    )
    monkeypatch.setattr(PersonalContextSyncAdapter, "apply_inbound", owner)
    with pytest.raises(ValueError):
        _validate(body, binding)
    owner.assert_not_called()


RAW_INTEGER_PATHS = [
    "schema_version",
    "adapter_version",
    "server_cursor",
    "server_sequence",
    "entity_version",
    "object_revision",
    "payload_size_bytes",
    "payload.schema_version",
    "payload.purge_generation",
    "routing_metadata.purge_generation",
    "routing_metadata.personal_context_authority.profile_publication_sequence",
    "routing_metadata.personal_context_authority.batch_ordinal",
    "routing_metadata.personal_context_authority.batch_size",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", RAW_INTEGER_PATHS)
@pytest.mark.parametrize("value", [True, "1", 1.0])
async def test_raw_http_rejects_coercible_barrier_numbers(tmp_path, path, value):
    _types()
    body = copy.deepcopy(FIXTURE["response"])
    _change(body["envelopes"][0], path, value)
    client = _client(lambda _: httpx.Response(200, json=body))
    try:
        request = sync_schemas.SyncV2PullRequest(
            dataset_id="dataset-a",
            device_id="device-a",
            domains=["personal_context.purge"],
        )
        with pytest.raises(ValueError):
            await client.pull_sync_v2_personal_context_purge(request)
    finally:
        await client.close()


def test_generation_jump_is_separate_from_transport_revision(tmp_path):
    body = _envelope()
    body["payload"]["purge_generation"] = 9
    body["entity_version"] = 9
    body["routing_metadata"]["purge_generation"] = 9
    _sign(body)
    assert _validate(body, _binding(tmp_path, generation=5)).purge_generation == 9


def test_stale_link_generation_cannot_admit_barrier(tmp_path):
    with pytest.raises(ValueError):
        _validate(_envelope(), _binding(tmp_path, generation=1))


def test_optional_top_authority_must_match_routing(tmp_path):
    body = _envelope()
    body["authority"] = copy.deepcopy(
        body["routing_metadata"]["personal_context_authority"]
    )
    assert _validate(body, _binding(tmp_path)).batch_size == 1
    body["authority"]["profile_publication_sequence"] += 1
    with pytest.raises(ValueError):
        _validate(body, _binding(tmp_path))


def test_prejournal_local_removal_cannot_ack(tmp_path):
    binding = _binding(tmp_path, generation=0)
    local_generation_after_removal = 1
    assert (
        _validate(_envelope(), binding).purge_generation
        == local_generation_after_removal
    )
    # Removal has destroyed the old integrity key. No new-key substitution or receipt.
    with pytest.raises(ValueError):
        PersonalContextSyncAdapter(
            integrity_key=b"", integrity_key_id=binding.integrity_key_id
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("linked_generation", True),
        ("linked_generation", "0"),
        ("dataset_id", ""),
        ("profile_id", "other"),
        ("authenticated_principal_id", ""),
    ],
)
def test_control_binding_rejects_invalid_values(tmp_path, field, value):
    binding = _binding(tmp_path)
    with pytest.raises(ValueError):
        replace(binding, **{field: value})


@pytest.mark.asyncio
async def test_purge_pull_is_control_only(tmp_path):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=FIXTURE["response"])

    service, client, _, repository, binding, _ = _transport(tmp_path, handler)
    before = repository.get_personal_context_link_state(
        server_profile_id="server-a",
        authenticated_principal_id=binding.authenticated_principal_id,
    )
    try:
        response = await service._pull_v2_personal_context_purge(binding=binding)
        assert response["envelopes"][0]["envelope_id"] == _envelope()["envelope_id"]
        assert requests[0].url.params.get_list("domain") == ["personal_context.purge"]
        assert requests[0].url.params["device_id"] == "device-a"
        assert requests[0].url.path == "/api/v1/sync/pull"
        assert (
            repository.get_personal_context_link_state(
                server_profile_id="server-a",
                authenticated_principal_id=binding.authenticated_principal_id,
            )
            == before
        )
        with pytest.raises(
            ValueError, match="personal_context_requires_reviewed_first_link"
        ):
            await service.pull_v2_envelopes(
                dataset_id="dataset-a",
                device_id="device-a",
                domains=["personal_context.purge"],
            )
        assert len(requests) == 1
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_barrier_with_null_next_cursor_is_delivered(tmp_path):
    service, client, _, _, binding, _ = _transport(
        tmp_path, lambda _: httpx.Response(200, json=FIXTURE["response"])
    )
    try:
        page = await service._pull_v2_personal_context_purge(binding=binding)
        assert page["next_cursor"] is None and len(page["envelopes"]) == 1
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_empty_has_more_with_null_cursor_is_retryable(tmp_path):
    body = {
        "dataset_id": "dataset-a",
        "envelopes": [],
        "next_cursor": None,
        "has_more": True,
    }
    service, client, _, _, binding, _ = _transport(
        tmp_path, lambda _: httpx.Response(200, json=body)
    )
    try:
        assert await service._pull_v2_personal_context_purge(binding=binding) == body
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_id", "other"),
        ("next_cursor", 1),
        ("next_cursor", "0"),
        ("next_cursor", "-1"),
        ("next_cursor", " 1"),
        ("next_cursor", "1.0"),
        ("next_cursor", "invalid-token"),
        ("has_more", "true"),
    ],
)
async def test_purge_pull_rejects_malformed_response_scope(tmp_path, field, value):
    body = copy.deepcopy(FIXTURE["response"])
    body[field] = value
    service, client, _, _, binding, _ = _transport(
        tmp_path, lambda _: httpx.Response(200, json=body)
    )
    try:
        with pytest.raises(ValueError):
            await service._pull_v2_personal_context_purge(binding=binding)
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["pull", "ack"])
@pytest.mark.parametrize("change", ["principal", "revision", "link", "peer"])
async def test_changed_authenticated_context_rejects_response(
    tmp_path, operation, change
):
    def handler(request):
        if change == "principal":
            provider.context = SimpleNamespace(
                **{**vars(provider.context), "auth_token": "other-key"}
            )
        elif change == "revision":
            provider.revision += 2  # Also detects A -> B -> A between awaits.
        elif change == "peer":
            provider.context = SimpleNamespace(
                **{**vars(provider.context), "base_url": "https://other.example"}
            )
        else:
            repository.set_personal_context_link_state(
                **{**link, "key_record_id": "other-key-record"}
            )
        return httpx.Response(
            200,
            json=FIXTURE["response"] if operation == "pull" else _ack_response(request),
        )

    service, client, provider, repository, binding, link = _transport(tmp_path, handler)
    try:
        with pytest.raises(ValueError):
            if operation == "pull":
                await service._pull_v2_personal_context_purge(binding=binding)
            else:
                await service._ack_v2_personal_context_purge(
                    receipt=_validate(_envelope(), binding), applied_at=APPLIED_AT
                )
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("device_id", "other"),
        ("dataset_id", "other"),
        ("authority_id", "other"),
        ("integrity_key_id", "other"),
        ("key_record_id", "other"),
        ("linked_generation", 2),
        ("authenticated_principal_id", None),
        ("server_profile_id", "other"),
    ],
)
async def test_wrong_stored_link_cannot_request_control(tmp_path, field, value):
    requests = []
    service, client, _, _, binding, _ = _transport(
        tmp_path,
        lambda r: requests.append(r) or httpx.Response(200, json=FIXTURE["response"]),
    )
    try:
        with pytest.raises(ValueError):
            await service._pull_v2_personal_context_purge(
                binding=replace(binding, **{field: value})
            )
        assert requests == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ack_serializes_exact_adapter_one_cursor(tmp_path):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=_ack_response(request))

    service, client, _, repository, binding, _ = _transport(tmp_path, handler)
    receipt = _validate(_envelope(), binding)
    before = repository.get_personal_context_link_state(
        server_profile_id="server-a",
        authenticated_principal_id=binding.authenticated_principal_id,
    )
    try:
        await service._ack_v2_personal_context_purge(
            receipt=receipt, applied_at=APPLIED_AT
        )
        await service._ack_v2_personal_context_purge(
            receipt=receipt, applied_at=APPLIED_AT
        )
        body = json.loads(requests[0].content)
        assert requests[0].url.path == "/api/v1/sync/device-acknowledgments"
        assert body == {
            "dataset_id": "dataset-a",
            "device_id": "device-a",
            "domain_acks": [
                {
                    "domain": "personal_context.purge",
                    "through_server_sequence": 1,
                    "adapter_version": 1,
                    "applied_at": APPLIED_AT,
                    "idempotency_key": receipt.ack_idempotency_key,
                }
            ],
            "blob_acks": [],
            "blob_id_acks": [],
        }
        assert requests[0].content == requests[1].content
        assert (
            repository.get_personal_context_link_state(
                server_profile_id="server-a",
                authenticated_principal_id=binding.authenticated_principal_id,
            )
            == before
        )
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_id", "other"),
        ("device_id", "other"),
        ("through_server_sequence", 2),
        ("through_server_sequence", True),
        ("adapter_version", 2),
        ("idempotency_key", "other"),
        ("applied_at", "other"),
    ],
)
async def test_ack_rejects_mismatched_confirmation(tmp_path, field, value):
    def handler(request):
        body = _ack_response(request)
        body["domain_acks"]["personal_context.purge"][field] = value
        return httpx.Response(200, json=body)

    service, client, _, _, binding, _ = _transport(tmp_path, handler)
    try:
        with pytest.raises(ValueError):
            await service._ack_v2_personal_context_purge(
                receipt=_validate(_envelope(), binding), applied_at=APPLIED_AT
            )
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["pull", "ack"])
async def test_policy_denial_prevents_control_http(tmp_path, operation):
    requests = []
    service, client, _, _, binding, _ = _transport(
        tmp_path, lambda r: requests.append(r) or httpx.Response(200, json={})
    )

    class Deny:
        def require_allowed(self, *, action_id):
            raise PermissionError(action_id)

    service.policy_enforcer = Deny()
    try:
        with pytest.raises(PermissionError):
            if operation == "pull":
                await service._pull_v2_personal_context_purge(binding=binding)
            else:
                await service._ack_v2_personal_context_purge(
                    receipt=_validate(_envelope(), binding), applied_at=APPLIED_AT
                )
        assert requests == []
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "domains,echo",
    [
        (["personal_context.record"], False),
        (["personal_context.purge", "notes"], False),
        (["personal_context.purge"], True),
    ],
)
async def test_client_cannot_expand_purge_control_scope(domains, echo):
    _types()
    requests = []
    client = _client(lambda r: requests.append(r) or httpx.Response(200, json={}))
    try:
        request = sync_schemas.SyncV2PullRequest(
            dataset_id="dataset-a",
            device_id="device-a",
            domains=domains,
            include_own_changes=echo,
        )
        with pytest.raises(ValueError):
            await client.pull_sync_v2_personal_context_purge(request)
        assert requests == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_unproved_static_client_cannot_pull_purge(tmp_path):
    binding = _binding(tmp_path)
    requests = []
    client = _client(lambda r: requests.append(r) or httpx.Response(200, json={}))
    try:
        service = ServerSyncService(
            client=client, state_repository=SyncStateRepository(tmp_path / "sync.db")
        )
        with pytest.raises(ValueError, match="authenticated_context_required"):
            await service._pull_v2_personal_context_purge(binding=binding)
        assert requests == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_changed_policy_rejects_control_response(tmp_path):
    class Policy:
        denied = False

        def require_allowed(self, *, action_id):
            if self.denied:
                raise PermissionError(action_id)

    policy = Policy()

    def handler(request):
        policy.denied = True
        return httpx.Response(200, json=FIXTURE["response"])

    service, client, _, _, binding, _ = _transport(tmp_path, handler)
    service.policy_enforcer = policy
    try:
        with pytest.raises(PermissionError):
            await service._pull_v2_personal_context_purge(binding=binding)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_purge_fallback_preserves_supplied_cursor_without_promoting_it(tmp_path):
    body = copy.deepcopy(FIXTURE["response"])
    body["next_cursor"] = "0"
    body["has_more"] = True
    service, client, _, _, binding, _ = _transport(
        tmp_path, lambda _: httpx.Response(200, json=body)
    )
    try:
        page = await service._pull_v2_personal_context_purge(
            binding=binding, cursor="0"
        )
        assert page["next_cursor"] == "0"
        assert _validate(page["envelopes"][0], binding).server_cursor == 1
    finally:
        await client.close()


def test_control_validation_error_does_not_echo_supplied_content():
    _types()
    body = _envelope()
    body["payload"]["extra"] = "private-canary-never-echo"
    with pytest.raises(ValueError) as error:
        sync_schemas.PersonalContextPurgeWireEnvelope.model_validate(body)
    assert "private-canary-never-echo" not in str(error.value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("server_cursor", True),
        ("server_cursor", 0),
        ("purge_generation", 0),
        ("batch_size", 101),
        ("batch_ordinal", 1),
        ("payload_hash", None),
        ("barrier_digest", "wrong"),
        ("ack_idempotency_key", ""),
    ],
)
def test_immutable_receipt_rejects_invalid_control_metadata(tmp_path, field, value):
    receipt = _validate(_envelope(), _binding(tmp_path))
    with pytest.raises(ValueError):
        replace(receipt, **{field: value})


def test_owner_requires_durable_resolved_path(tmp_path):
    models = _types()
    owner = models.PersonalContextOwner(
        canonical_db_path=str(tmp_path / "subdir" / ".." / "profile.db"),
        profile_id="profile-1",
    )
    assert owner.canonical_db_path == str(tmp_path / "profile.db")
    with pytest.raises(ValueError, match="not_durable"):
        models.PersonalContextOwner(
            canonical_db_path=":memory:", profile_id="profile-1"
        )


def test_equivalent_cursor_aliases_preserve_receipt_identity(tmp_path):
    binding = _binding(tmp_path)
    body = _envelope()
    receipt = _validate(body, binding)
    body["server_sequence"] = body.pop("server_cursor")
    assert _validate(body, binding) == receipt


@pytest.mark.asyncio
async def test_opaque_versioned_cursor_is_not_a_barrier_cursor(tmp_path):
    body = copy.deepcopy(FIXTURE["response"])
    body["next_cursor"] = "eyJ2IjoxfQ." + "a" * 43
    service, client, _, _, binding, _ = _transport(
        tmp_path, lambda _: httpx.Response(200, json=body)
    )
    try:
        page = await service._pull_v2_personal_context_purge(binding=binding)
        assert page["next_cursor"] == body["next_cursor"]
        assert _validate(page["envelopes"][0], binding).server_cursor == 1
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timestamp,canonical",
    [
        ("2026-09-26T20:00:00.123Z", "2026-09-26T20:00:00.123000+00:00"),
        ("2026-09-26T22:00:00+02:00", "2026-09-26T20:00:00+00:00"),
    ],
)
async def test_ack_timestamp_matches_server_normalization(
    tmp_path, timestamp, canonical
):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        body = _ack_response(request)
        body["domain_acks"]["personal_context.purge"]["applied_at"] = canonical
        return httpx.Response(200, json=body)

    service, client, _, _, binding, _ = _transport(tmp_path, handler)
    receipt = _validate(_envelope(), binding)
    try:
        first = await service._ack_v2_personal_context_purge(
            receipt=receipt, applied_at=timestamp
        )
        second = await service._ack_v2_personal_context_purge(
            receipt=receipt, applied_at=timestamp
        )
        assert first == second
        assert sent[0] == sent[1]
        assert sent[0]["domain_acks"][0]["applied_at"] == canonical
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timestamp", ["not-a-timestamp", "2026-09-26T20:00:00", "2026-09-26"]
)
async def test_invalid_ack_timestamp_never_reaches_server(tmp_path, timestamp):
    sent = []
    service, client, _, _, binding, _ = _transport(
        tmp_path, lambda request: sent.append(request) or httpx.Response(200, json={})
    )
    try:
        with pytest.raises(ValueError):
            await service._ack_v2_personal_context_purge(
                receipt=_validate(_envelope(), binding), applied_at=timestamp
            )
        assert sent == []
    finally:
        await client.close()
