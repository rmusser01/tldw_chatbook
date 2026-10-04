"""F9 recovery retains original peer authority and settles off-loop owner reads."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import httpx
import pytest

from Tests.Personal_Context import test_purge_owner_composition as owners
from Tests.Personal_Context import test_purge_service as coordinator
from Tests.Sync_Interop import test_personal_context_committed_purge_ack as ack
from Tests.UI import test_personal_context_purge_app_flow as flow

installation = flow.installation
canonical = flow.canonical
composition = flow.composition
record_factory = flow.record_factory
observed_binding = flow.observed_binding
transport = flow.transport
factory_app = flow.factory_app

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture(autouse=True)
def unadmitted_check(observed_binding, request, monkeypatch):
    parameters = getattr(getattr(request.node, "callspec", None), "params", {})
    if parameters.get("action") == "check":
        monkeypatch.setattr(
            owners, "_begin", lambda case: ack._link(case[2], case[5].binding)
        )


async def _factory(app):
    app._capture_personal_context_purge_sync_sources()
    service = await asyncio.to_thread(app._compose_personal_context_purge)
    assert isinstance(service, coordinator.purge_service.PersonalContextPurgeService)
    return service


@pytest.mark.asyncio
async def test_factory_action_retains_original_authenticated_peer(
    factory_app, composition, transport
):
    service = await _factory(factory_app)
    provider = transport[3]
    # Same principal/token, replaced authenticated header observation. Runtime
    # revision alone cannot detect this replacement; the action may not rebind.
    provider.context = SimpleNamespace(
        **{
            **vars(provider.context),
            "server_headers": {
                **provider.context.server_headers,
                "X-Intent-Probe": "replacement",
            },
        }
    )

    result = await service.resume()

    assert result.state == "attention_required"
    assert result.reason == "personal_context_purge_proof_required"
    assert transport[2] == []
    assert owners._stored(composition[0]).phase == "received"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["check", "finish"])
async def test_factory_action_never_resolves_credentials_or_link_sql_on_ui_loop(
    factory_app, composition, transport, monkeypatch, action
):
    ui_thread = threading.get_ident()
    provider = transport[3]
    state = factory_app.sync_state_repository
    credential_reads, link_reads = [], []
    original_context = provider.get_active_context
    original_link = state.get_personal_context_link_state

    def cold_context():
        creator = threading.get_ident()
        credential_reads.append(creator)
        assert creator != ui_thread, "cold credential read blocked the UI loop"
        return original_context()

    def link(**options):
        creator = threading.get_ident()
        link_reads.append(creator)
        assert creator != ui_thread, "link SQL read blocked the UI loop"
        return original_link(**options)

    monkeypatch.setattr(provider, "get_active_context", cold_context)
    monkeypatch.setattr(state, "get_personal_context_link_state", link)
    native = ack._observe_native_proof(state, monkeypatch)

    def respond(request):
        assert threading.get_ident() == ui_thread
        if request.method == "GET":
            return httpx.Response(
                200,
                json=coordinator._page(
                    composition, envelopes=[coordinator._barrier(composition)]
                ),
            )
        return httpx.Response(200, json=ack._ack_response(request))

    provider.reply = respond
    service = await _factory(factory_app)
    result = await (
        service.check_server_deletion() if action == "check" else service.resume()
    )

    assert result.state == "acknowledged"
    assert credential_reads and all(value != ui_thread for value in credential_reads)
    if action == "check":
        assert link_reads and all(value != ui_thread for value in link_reads)
    assert [call.method for call in transport[2]] == (
        ["GET", "POST"] if action == "check" else ["POST"]
    )
    assert native.opened and native.closed == native.opened and not native.active


@pytest.mark.asyncio
async def test_local_integrity_status_returns_pending_before_old_key_reads(
    factory_app, composition, transport, monkeypatch
):
    service = await _factory(factory_app)
    monkeypatch.setattr(service, "_integrity_adapter", flow._forbidden)

    result = await asyncio.to_thread(service.check_local_integrity)

    assert result.state == "retry_required"
    assert result.generation == composition[0][5].purge_generation
    assert transport[2] == []


@pytest.mark.asyncio
async def test_factory_retains_credential_generation_during_custodian_composition(
    factory_app, composition, transport, monkeypatch
):
    from tldw_chatbook.Personal_Context import purge_bootstrap
    from tldw_chatbook.Personal_Context.purge_models import PersonalContextPurgeResult

    transport[3]._credential_store = SimpleNamespace(_read_generation=1)
    positive = await _factory(factory_app)
    assert positive._peer[0] is transport[1]
    held, release = threading.Event(), threading.Event()
    original = purge_bootstrap.build_purge_custodians

    def custodians():
        value = original()
        assert value[0] is composition[1][3] and value[2][0] is composition[4]
        held.set()
        release.wait()
        return value

    monkeypatch.setattr(purge_bootstrap, "build_purge_custodians", custodians)
    work = asyncio.create_task(
        asyncio.to_thread(factory_app._compose_personal_context_purge)
    )
    try:
        assert await asyncio.to_thread(held.wait, 10)
        transport[3]._credential_store._read_generation += 2
    finally:
        release.set()
        result = await work
    assert isinstance(result, PersonalContextPurgeResult)
    assert result.state == "attention_required"
    assert result.reason == "personal_context_purge_proof_required"
    assert transport[2] == [] and owners._stored(composition[0]).phase == "received"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "change"),
    [
        ("check", "generation"),
        ("check", "cache"),
        ("check", "policy"),
        ("finish", "generation"),
        ("finish", "cache"),
    ],
)
async def test_transport_keeps_native_capture_observations_after_settlement(
    factory_app, composition, transport, monkeypatch, action, change
):
    provider = transport[3]
    provider._credential_store = SimpleNamespace(_read_generation=1)
    provider._cached_client = transport[1]
    provider._cached_client_key = ("original",)
    service = await _factory(factory_app)
    if action == "finish":
        journal = await asyncio.to_thread(
            service._cleanup, composition[0][5], service._peer
        )
        assert journal.phase == "keys_removed"
    server = factory_app.server_sync_service
    original = server._purge_local
    observed = []

    async def settled(operation):
        result = await original(operation)
        if not observed:
            server._require_purge_peer_sources(service._peer, service._peer_sources)
            observed.append(True)
            if change == "generation":
                provider._credential_store._read_generation += 1
            elif change == "cache":
                provider._cached_client = None
                provider._cached_client_key = None
            else:

                def deny(*, action_id):
                    assert action_id == "sync.v2.restore.pull.server"
                    raise ValueError("disposable_policy_denied")

                server.policy_enforcer = SimpleNamespace(require_allowed=deny)
        return result

    monkeypatch.setattr(server, "_purge_local", settled)
    provider.reply = lambda request: httpx.Response(
        200,
        json=(
            coordinator._page(composition)
            if request.method == "GET"
            else ack._ack_response(request)
        ),
    )
    with pytest.raises(ValueError, match="policy_denied|context_changed"):
        if action == "check":
            await server._pull_v2_personal_context_purge(
                binding=service._binding, expected_peer=service._peer
            )
        else:
            await server.acknowledge_committed_personal_context_purge(
                receipt=composition[0][5],
                journal_verifier=service._verifier,
                expected_peer=service._peer,
            )
    assert observed == [True] and transport[2] == []
