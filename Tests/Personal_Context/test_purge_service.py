"""Receive-only orchestration uses original owners and exact committed proof."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import sqlite3
import threading
from contextlib import closing, contextmanager
from dataclasses import replace

import httpx
import pytest
from tldw_profile_core.canonical import canonical_json_bytes

from Tests.Personal_Context import test_purge_owner_composition as owners
from Tests.Sync_Interop import test_personal_context_committed_purge_ack as ack
from Tests.Sync_Interop import test_personal_context_purge_transport as wire
from tldw_chatbook.Personal_Context import purge_service
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.key_protector import InMemoryProfileKeyProtector
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalVerifier
from tldw_chatbook.Personal_Context.purge_registry import open_purge_registry
from tldw_chatbook.Personal_Context.service import PersonalContextService
from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

canonical = owners.canonical
installation = owners.installation
composition = owners.composition
observed_binding = ack.observed_binding
transport = ack.transport


@pytest.fixture(autouse=True)
def receive_without_admitted_journal(observed_binding, request, monkeypatch):
    parameters = getattr(getattr(request.node, "callspec", None), "params", {})
    if (
        request.node.name.startswith("test_check_")
        or parameters.get("gate") == "received"
    ):
        monkeypatch.setattr(
            owners, "_begin", lambda case: ack._link(case[2], case[5].binding)
        )


def _barrier(composition):
    """Adapt only disposable fixture identities; actual-peer proof is separate."""
    binding = composition[0][5].binding
    envelope = wire._envelope()
    envelope["dataset_id"] = binding.dataset_id
    envelope["object_id"] = binding.profile_id
    envelope["payload"] = {
        "schema_version": 1,
        "profile_id": binding.profile_id,
        "purge_generation": binding.linked_generation + 1,
    }
    envelope["entity_version"] = envelope["payload"]["purge_generation"]
    envelope["routing_metadata"]["integrity_key_id"] = binding.integrity_key_id
    envelope["routing_metadata"]["profile_id"] = binding.profile_id
    envelope["routing_metadata"]["purge_generation"] = envelope["entity_version"]
    body = canonical_json_bytes(envelope["payload"])
    envelope["payload_size_bytes"] = len(body)
    envelope["payload_hash"] = (
        "hmac-sha256-v1:" + hmac.new(b"i" * 32, body, hashlib.sha256).hexdigest()
    )
    return envelope


def _page(composition, *, envelopes=(), has_more=False, next_cursor=None):
    return {
        "dataset_id": composition[0][5].binding.dataset_id,
        "envelopes": list(envelopes),
        "has_more": has_more,
        "next_cursor": next_cursor,
    }


def _coordinator(composition, transport, **overrides):
    case, original, canonical, interviews, custodian, runtime = composition
    registry = case[2]
    options = {
        "canonical": canonical,
        "interviews": interviews,
        "canonical_key_protector": original[3],
        "link_key_custodians": (custodian,),
        "runtime": runtime,
        "server_service": transport[0],
        "state_repository": registry.state_repository,
        "lifecycle": registry.lifecycle,
        "journal_verifier": case[4],
        "receipt_protector": registry.receipt_protector,
        "binding": case[5].binding,
    }
    options.update(overrides)
    return purge_service.PersonalContextPurgeService(**options)


def _content_snapshot(composition):
    case, original, _canonical, _interviews, _custodian, runtime = composition
    stores = []
    for path in (original[0].db_path, case[0]._path, case[2].state_repository.db_path):
        with closing(sqlite3.connect(path)) as connection:
            stores.append(tuple(connection.iterdump()))
    return (
        tuple(stores),
        runtime.personal_context_service,
        runtime.personal_context_outbox_dispatcher,
        runtime.personal_context_dataset_id,
        dict(runtime.dataset_keys),
    )


@pytest.mark.asyncio
async def test_original_cleanup_positive_precedes_coordinator(composition, transport):
    try:
        journal = owners.cleanup(composition)
        assert journal.phase == "keys_removed"
        assert all(target.deleted for target in journal.custody_targets)
        assert transport[2] == []
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_resume_ack_only_after_all_owners_and_durable_phase(
    composition, transport
):
    case = composition[0]
    assert owners._stored(case).phase == "received"

    def response(request):
        journal = owners._stored(case)
        assert journal.phase == "keys_removed"
        assert all(target.deleted for target in journal.custody_targets)
        assert composition[1][3].is_empty and case[1].is_empty
        assert composition[5].personal_context_service is None
        return httpx.Response(200, json=ack._ack_response(request))

    transport[3].reply = response
    try:
        result = await _coordinator(composition, transport).resume()
        assert result.state == "acknowledged"
        assert result.generation == case[5].purge_generation
        assert owners._stored(case).phase == "acknowledged"
        assert [request.method for request in transport[2]] == ["POST"]
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_lost_ack_retries_original_parameters_without_refetch(
    composition, transport
):
    def lost(request):
        raise httpx.ReadError("disposable lost response", request=request)

    transport[3].reply = lost
    try:
        service = _coordinator(composition, transport)
        assert (await service.resume()).state == "retry_required"
        before = owners._stored(composition[0])
        assert before.phase == "keys_removed"
        transport[3].reply = None
        assert (
            await _coordinator(composition, transport).resume()
        ).state == "acknowledged"
        assert owners._stored(composition[0]).applied_at == before.applied_at
        assert len(transport[2]) == 2
        assert transport[2][0].content == transport[2][1].content
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_ack_commit_failure_keeps_exact_cleanup_retryable(
    composition, transport, monkeypatch
):
    state = composition[0][2].state_repository
    saved = state.advance_personal_context_purge

    def fail_terminal(**options):
        if options["phase"] == "acknowledged":
            raise OSError("disposable terminal checkpoint failure")
        return saved(**options)

    monkeypatch.setattr(state, "advance_personal_context_purge", fail_terminal)
    try:
        assert (
            await _coordinator(composition, transport).resume()
        ).state == "retry_required"
        assert owners._stored(composition[0]).phase == "keys_removed"
        first = json.loads(transport[2][0].content)
        monkeypatch.setattr(state, "advance_personal_context_purge", saved)
        assert (
            await _coordinator(composition, transport).resume()
        ).state == "acknowledged"
        assert json.loads(transport[2][1].content) == first
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_local_fence_discovery_never_sends_http_or_cleans_content(
    composition, transport
):
    try:
        before = owners._stored(composition[0])
        result = _coordinator(composition, transport).recover_local_fence()
        assert result.state == "retry_required"
        assert result.generation == before.receipt.purge_generation
        assert owners._stored(composition[0]) == before
        assert transport[2] == []
        assert not composition[1][3].is_empty
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize("next_cursor", [None, "1"])
async def test_check_valid_completed_fallback_admits_delivered_cursor(
    composition, transport, next_cursor
):
    case = composition[0]
    assert case[2].lifecycle.committed_records(case[3]) == ()
    barrier = _barrier(composition)

    def response(request):
        if request.url.path.endswith("/pull"):
            return httpx.Response(
                200,
                json=_page(
                    composition,
                    envelopes=(barrier,),
                    next_cursor=next_cursor,
                    has_more=next_cursor == "1" and len(transport[2]) == 1,
                ),
            )
        assert owners._stored(case).phase == "keys_removed"
        return httpx.Response(200, json=ack._ack_response(request))

    transport[3].reply = response
    try:
        result = await _coordinator(composition, transport).check_server_deletion()
        assert result.state == "acknowledged"
        journal = owners._stored(case)
        assert journal.phase == "acknowledged"
        assert journal.receipt.server_cursor == barrier["server_cursor"]
        assert len(transport[2]) == (2 if next_cursor is None else 3)
        sent = json.loads(transport[2][-1].content)["domain_acks"][0]
        assert sent["through_server_sequence"] == barrier["server_cursor"]
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize("has_more", [False, True])
async def test_check_empty_page_never_admits_or_deletes(
    composition, transport, has_more
):
    case = composition[0]
    before = _content_snapshot(composition)
    transport[3].reply = lambda _request: httpx.Response(
        200, json=_page(composition, has_more=has_more)
    )
    try:
        result = await _coordinator(composition, transport).check_server_deletion()
        assert result.state == ("retry_required" if has_more else "no_barrier")
        assert case[2].lifecycle.committed_records(case[3]) == ()
        assert not composition[1][3].is_empty and not case[1].is_empty
        assert len(transport[2]) == 1
        assert _content_snapshot(composition) == before
        assert all(request.url.path.endswith("/pull") for request in transport[2])
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_check_bad_hmac_never_admits_or_deletes(composition, transport):
    case = composition[0]
    before = _content_snapshot(composition)
    barrier = _barrier(composition)
    barrier["payload_hash"] = "hmac-sha256-v1:" + "0" * 64
    transport[3].reply = lambda _request: httpx.Response(
        200, json=_page(composition, envelopes=(barrier,))
    )
    try:
        result = await _coordinator(composition, transport).check_server_deletion()
        assert result.state == "attention_required"
        assert case[2].lifecycle.committed_records(case[3]) == ()
        assert not composition[1][3].is_empty and not case[1].is_empty
        assert len(transport[2]) == 1
        assert _content_snapshot(composition) == before
        assert all(request.url.path.endswith("/pull") for request in transport[2])
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase", ["canonical_removed", "drafts_removed", "sync_removed", "keys_removed"]
)
async def test_interrupted_owner_checkpoint_withholds_ack_then_recovers(
    composition, transport, monkeypatch, phase
):
    case = composition[0]
    state = case[2].state_repository
    saved = state.advance_personal_context_purge

    def interrupted(**options):
        if options["phase"] == phase:
            raise OSError("disposable interrupted owner checkpoint")
        return saved(**options)

    monkeypatch.setattr(state, "advance_personal_context_purge", interrupted)
    try:
        before = owners._stored(case)
        assert (
            await _coordinator(composition, transport).resume()
        ).state == "retry_required"
        assert transport[2] == []
        assert owners._stored(case).phase != "keys_removed"
        monkeypatch.setattr(state, "advance_personal_context_purge", saved)
        assert (
            await _coordinator(composition, transport).resume()
        ).state == "acknowledged"
        final = owners._stored(case)
        assert (final.receipt, final.applied_at) == (before.receipt, before.applied_at)
        assert len(transport[2]) == 1
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_terminal_restart_uses_only_reopened_receipt_custody(
    composition, transport, monkeypatch
):
    case, original, _canonical, _interviews, custodian, _runtime = composition
    before = owners.cleanup(composition)

    def forbidden(*_args, **_options):
        pytest.fail("terminal coordinator touched deleted content/link custody")

    for keys in (original[3], case[1]):
        for method in ("load", "load_or_create", "replace", "delete"):
            monkeypatch.setattr(keys, method, forbidden)
    for method in (
        "load",
        "stage",
        "load_storage_key",
        "load_or_create_storage_key",
        "delete",
        "delete_storage_key",
    ):
        monkeypatch.setattr(custodian, method, forbidden)
    registry = open_purge_registry(
        data_dir=original[0].db_path.parent, canonical_db_path=case[3].canonical_db_path
    )
    verifier = PurgeJournalVerifier(
        lifecycle=registry.lifecycle, receipt_protector=registry.receipt_protector
    )
    canonical = PersonalContextService.for_server_purge(
        owner=case[3], lifecycle=registry.lifecycle, journal_verifier=verifier
    )
    interviews = InterviewDraftRepository.for_server_purge(
        case[0]._path,
        key_protector=case[1],
        owner=case[3],
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    runtime = LocalFirstSyncService(
        server_service=None,
        state_repository=registry.state_repository,
        local_store=None,
    )
    transport[0].state_repository = registry.state_repository
    reopened = (
        (*case[:2], registry, case[3], verifier, case[5]),
        original,
        canonical,
        interviews,
        custodian,
        runtime,
    )
    try:
        service = _coordinator(reopened, transport)
        assert (await service.resume()).state == "acknowledged"
        assert owners._stored(reopened[0]).applied_at == before.applied_at
        assert len(transport[2]) == 1
        transport[2].clear()
        transport[3].reply = forbidden
        assert (await service.resume()).state == "acknowledged"
        assert (await service.check_server_deletion()).state == "acknowledged"
        assert service.recover_local_fence().state == "acknowledged"
        assert transport[2] == []
    finally:
        await transport[1].close()
        registry.state_repository.close()


@pytest.mark.asyncio
async def test_http_has_no_exclusive_lifecycle_or_live_native_proof(
    composition, transport, monkeypatch
):
    state = composition[0][2].state_repository
    evidence = ack._observe_native_proof(state, monkeypatch)
    probe = PersonalContextLifecycle(state_repository=state, timeout=0)

    async def response(request):
        assert not evidence.active

        async def distinct_task():
            with probe.mutation(composition[0][3]):
                return True

        assert await asyncio.create_task(distinct_task())
        return httpx.Response(200, json=ack._ack_response(request))

    transport[3].reply = response
    try:
        assert (
            await _coordinator(composition, transport).resume()
        ).state == "acknowledged"
        assert evidence.opened and evidence.opened == evidence.closed
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gate", ["discovery", "received", "canonical_removed", "acknowledged"]
)
async def test_repeated_cancellation_settles_actual_native_worker(
    composition, transport, monkeypatch, gate
):
    state = composition[0][2].state_repository
    held, release = threading.Event(), threading.Event()
    if gate == "discovery":
        evidence = ack._observe_native_proof(
            state, monkeypatch, held=held, release=release
        )
    else:
        saved_begin = state.begin_personal_context_purge
        saved_advance = state.advance_personal_context_purge
        saved_transaction = state._purge_control_transaction
        active = threading.local()
        evidence = []

        def begin(*arguments, **options):
            active.selected = gate == "received"
            try:
                return saved_begin(*arguments, **options)
            finally:
                active.selected = False

        def advance(**options):
            active.selected = options["phase"] == gate
            try:
                return saved_advance(**options)
            finally:
                active.selected = False

        @contextmanager
        def observed():
            creator = threading.get_ident()
            connection = None
            selected = getattr(active, "selected", False)
            try:
                with saved_transaction() as connection:
                    if selected:
                        assert connection.in_transaction
                        held.set()
                        release.wait()
                        assert connection.in_transaction
                    yield connection
            finally:
                if connection is not None:
                    assert threading.get_ident() == creator
                    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                        connection.execute("SELECT 1")
                    evidence.append(creator)

        monkeypatch.setattr(state, "begin_personal_context_purge", begin)
        monkeypatch.setattr(state, "advance_personal_context_purge", advance)
        monkeypatch.setattr(state, "_purge_control_transaction", observed)
    service = _coordinator(composition, transport)
    if gate == "received":
        barrier = _barrier(composition)
        transport[3].reply = lambda _request: httpx.Response(
            200, json=_page(composition, envelopes=(barrier,))
        )
        operation = service.check_server_deletion()
    else:
        operation = service.resume()
    work = asyncio.create_task(operation)
    try:
        await ack._wait_for_proof(work, held, release)
        for _attempt in range(3):
            work.cancel()
            await asyncio.sleep(0)
            assert not work.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
        if gate == "discovery":
            assert evidence.opened == evidence.closed and not evidence.active
            assert transport[2] == []
            assert owners._stored(composition[0]).phase == "received"
        else:
            assert evidence
            expected_phase = "keys_removed" if gate == "canonical_removed" else gate
            assert owners._stored(composition[0]).phase == expected_phase
            assert len(transport[2]) == (0 if gate == "canonical_removed" else 1)
            if gate == "received":
                assert transport[2][0].url.path.endswith("/pull")
                assert not composition[1][3].is_empty
    finally:
        release.set()
        if not work.done():
            with pytest.raises(asyncio.CancelledError):
                await work
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revision", "registry", "state_custody"])
async def test_post_http_source_change_never_publishes_acknowledgement(
    composition, transport, change
):
    service = _coordinator(composition, transport)

    def response(request):
        ack._change_source(change, transport[0], transport[3], composition[0][4])
        return httpx.Response(200, json=ack._ack_response(request))

    transport[3].reply = response
    try:
        assert (await service.resume()).state == "attention_required"
        assert owners._stored(composition[0]).phase == "keys_removed"
        assert len(transport[2]) == 1
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_selected_other_binding_cannot_hide_pending_local_fence(
    composition, transport
):
    binding = replace(composition[0][5].binding, device_id="different-device")
    try:
        service = _coordinator(composition, transport, binding=binding)
        assert service.recover_local_fence().state == "attention_required"
        assert (await service.check_server_deletion()).state == "attention_required"
        assert owners._stored(composition[0]).phase == "received"
        assert transport[2] == []
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_check_page_limit_keeps_real_barrier_unadmitted(composition, transport):
    case = composition[0]
    barrier = _barrier(composition)
    transport[3].reply = lambda _request: httpx.Response(
        200,
        json=_page(
            composition,
            envelopes=(barrier,),
            has_more=True,
            next_cursor=str(len(transport[2])),
        ),
    )
    try:
        assert (
            await _coordinator(composition, transport).check_server_deletion()
        ).state == "retry_required"
        assert len(transport[2]) == 4
        assert case[2].lifecycle.committed_records(case[3]) == ()
        assert not composition[1][3].is_empty
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["seal", "receipt_open", "write_admission"])
async def test_check_peer_change_after_original_seal_prevents_admission(
    composition, transport, monkeypatch, boundary
):
    case = composition[0]
    assert case[2].lifecycle.committed_records(case[3]) == ()
    before = _content_snapshot(composition)
    barrier = _barrier(composition)
    transport[3].reply = lambda _request: httpx.Response(
        200, json=_page(composition, envelopes=(barrier,))
    )
    crossed = []
    if boundary in {"seal", "receipt_open"}:
        protector = case[2].receipt_protector
        method = "seal" if boundary == "seal" else "open"
        saved = getattr(protector, method)

        def custody(*arguments, **options):
            value = saved(*arguments, **options)
            if not crossed:
                crossed.append(True)
                transport[3].revision += 1
            return value

        monkeypatch.setattr(protector, method, custody)
    else:
        state = case[2].state_repository
        saved_begin = state.begin_personal_context_purge
        saved_transaction = state._purge_control_transaction
        active = threading.local()

        def begin(*arguments, **options):
            active.admitting = True
            try:
                return saved_begin(*arguments, **options)
            finally:
                active.admitting = False

        @contextmanager
        def transaction():
            with saved_transaction() as connection:
                if getattr(active, "admitting", False) and not crossed:
                    assert connection.in_transaction
                    crossed.append(True)
                    transport[3].revision += 1
                yield connection

        monkeypatch.setattr(state, "begin_personal_context_purge", begin)
        monkeypatch.setattr(state, "_purge_control_transaction", transaction)
    try:
        result = await _coordinator(composition, transport).check_server_deletion()
        assert crossed and result.state == "attention_required"
        assert len(transport[2]) == 1
        assert case[2].lifecycle.committed_records(case[3]) == ()
        assert _content_snapshot(composition) == before
    finally:
        await transport[1].close()


def _change_coordinator_source(change, composition):
    case = composition[0]
    if change == "canonical_repository":
        composition[2]._repository = PersonalContextService.for_server_purge(
            owner=case[3], lifecycle=case[2].lifecycle, journal_verifier=case[4]
        )._repository
    elif change == "draft_protector":
        composition[3]._protector = InMemoryProfileKeyProtector()
    else:
        assert change == "runtime_registry"
        composition[5].state_repository = SyncStateRepository(
            case[2].state_repository.db_path
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["canonical_repository", "draft_protector", "runtime_registry"]
)
@pytest.mark.parametrize("interval", ["discovery", "cleanup", "ack"])
async def test_coordinator_only_source_changes_stop_next_boundary(
    composition, transport, monkeypatch, change, interval
):
    service = _coordinator(composition, transport)
    before = _content_snapshot(composition)
    completed = []
    if interval == "ack":
        saved_ack = transport[0].acknowledge_committed_personal_context_purge

        async def acknowledge(**options):
            result = await saved_ack(**options)
            completed.append(True)
            return result

        monkeypatch.setattr(
            transport[0], "acknowledge_committed_personal_context_purge", acknowledge
        )

        def response(request):
            _change_coordinator_source(change, composition)
            return httpx.Response(200, json=ack._ack_response(request))

        transport[3].reply = response
    else:
        method = "_discover" if interval == "discovery" else "_cleanup"
        saved = getattr(service, method)

        def local(*arguments):
            value = saved(*arguments)
            _change_coordinator_source(change, composition)
            completed.append(True)
            return value

        monkeypatch.setattr(service, method, local)
    try:
        assert (await service.resume()).state == "attention_required"
        assert completed
        expected_phase = "received" if interval == "discovery" else "keys_removed"
        assert owners._stored(composition[0]).phase == expected_phase
        assert len(transport[2]) == (1 if interval == "ack" else 0)
        if interval == "discovery":
            assert _content_snapshot(composition) == before
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["receipt_open", "write_admission"])
async def test_terminal_phase_rechecks_peer_after_original_custody(
    composition, transport, monkeypatch, boundary
):
    state = composition[0][2].state_repository
    saved_advance = state.advance_personal_context_purge
    saved_open = composition[0][2].receipt_protector.open
    saved_transaction = state._purge_control_transaction
    active = threading.local()
    crossed = []

    def change():
        if getattr(active, "terminal", False) and not crossed:
            crossed.append(True)
            transport[3].revision += 1

    def advance(**options):
        active.terminal = options["phase"] == "acknowledged"
        try:
            return saved_advance(**options)
        finally:
            active.terminal = False

    def opened(*arguments, **options):
        value = saved_open(*arguments, **options)
        if boundary == "receipt_open":
            change()
        return value

    @contextmanager
    def transaction():
        with saved_transaction() as connection:
            if boundary == "write_admission":
                assert connection.in_transaction
                change()
            yield connection

    monkeypatch.setattr(state, "advance_personal_context_purge", advance)
    monkeypatch.setattr(composition[0][2].receipt_protector, "open", opened)
    monkeypatch.setattr(state, "_purge_control_transaction", transaction)
    try:
        assert (
            await _coordinator(composition, transport).resume()
        ).state == "attention_required"
        assert crossed and len(transport[2]) == 1
        assert owners._stored(composition[0]).phase == "keys_removed"
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind", ["null_incomplete", "unchanged_incomplete", "incompatible"]
)
async def test_check_nonprogressing_or_incompatible_pages_preserve_all_content(
    composition, transport, kind
):
    before = _content_snapshot(composition)
    barrier = _barrier(composition)
    other = {
        **barrier,
        "envelope_id": barrier["envelope_id"] + "_other",
        "client_envelope_id": "ba852e00-24a3-4d6f-aa35-8bcd36b8d807",
    }

    def response(_request):
        return httpx.Response(
            200,
            json=_page(
                composition,
                envelopes=(barrier, other) if kind == "incompatible" else (barrier,),
                has_more=kind != "incompatible",
                next_cursor=None if kind == "null_incomplete" else "1",
            ),
        )

    transport[3].reply = response
    try:
        result = await _coordinator(composition, transport).check_server_deletion()
        assert result.state == (
            "attention_required" if kind == "incompatible" else "retry_required"
        )
        assert len(transport[2]) == (2 if kind == "unchanged_incomplete" else 1)
        assert _content_snapshot(composition) == before
        assert all(
            request.method == "GET" and request.url.path == "/api/v1/sync/pull"
            for request in transport[2]
        )
        assert all(
            request.url.params.get_list("domain") == ["personal_context.purge"]
            for request in transport[2]
        )
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_original_key_deletion_failure_is_bounded_and_retryable(
    composition, transport, monkeypatch
):
    before = owners._stored(composition[0])
    custodian = composition[4]
    saved = custodian.delete_storage_key
    attempted = []

    def failure(**_options):
        attempted.append(True)
        raise OSError("disposable private failure canary")

    monkeypatch.setattr(custodian, "delete_storage_key", failure)
    try:
        result = await _coordinator(composition, transport).resume()
        assert (
            result.state == "retry_required"
            and result.reason == "personal_context_purge_retry"
        )
        assert "canary" not in repr(result)
        assert attempted and transport[2] == []
        assert owners._stored(composition[0]).phase == "sync_removed"
        monkeypatch.setattr(custodian, "delete_storage_key", saved)
        assert (
            await _coordinator(composition, transport).resume()
        ).state == "acknowledged"
        final = owners._stored(composition[0])
        assert (final.receipt, final.applied_at) == (before.receipt, before.applied_at)
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_unexpected_owner_runtime_error_propagates_without_ack(
    composition, transport, monkeypatch
):
    def failure(**_options):
        raise RuntimeError("disposable programming error")

    monkeypatch.setattr(composition[4], "delete_storage_key", failure)
    try:
        with pytest.raises(RuntimeError, match="disposable programming error"):
            await _coordinator(composition, transport).resume()
        assert transport[2] == []
        assert owners._stored(composition[0]).phase == "sync_removed"
    finally:
        await transport[1].close()
