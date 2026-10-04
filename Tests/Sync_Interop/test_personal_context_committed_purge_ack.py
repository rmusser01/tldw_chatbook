"""Committed recovery proof must outlive mutable links and content keys."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from Tests.Personal_Context import test_purge_owner_composition as owners
from Tests.Personal_Context.conftest import record_factory as _record_factory
from Tests.Personal_Context.test_purge_inventory import _link
from Tests.Sync_Interop.test_personal_context_purge_transport import _ack_response
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.lifecycle import (
    PersonalContextLifecycle,
    PersonalContextLifecycleBusy,
)
from tldw_chatbook.Personal_Context.purge_journal import (
    PurgeJournalError,
    PurgeJournalVerifier,
    PurgeReceiptProtector,
)
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextPurgeJournalRecord,
)
from tldw_chatbook.Personal_Context.purge_registry import open_purge_registry
from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,
)
from tldw_chatbook.runtime_policy.types import RuntimeSourceState
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.tldw_api import APIConnectionError, TLDWAPIClient

canonical = owners.canonical
installation = owners.installation
composition = owners.composition
record_factory = _record_factory


async def _wait_for_proof(work, held, release):
    waiter = asyncio.create_task(asyncio.to_thread(held.wait))
    try:
        done, _pending = await asyncio.wait(
            (work, waiter), return_when=asyncio.FIRST_COMPLETED
        )
        if work in done:
            await work
            pytest.fail("ACK completed before original proof reached the gate")
        assert await waiter
    finally:
        if not waiter.done():
            release.set()
            held.set()  # Settle the readiness helper on an already failing path.
            await waiter


def _observe_native_proof(state, monkeypatch, *, held=None, release=None, gate=1):
    saved = state._purge_discovery_transaction
    evidence = SimpleNamespace(opened=[], closed=[], active=set(), reads=0)

    @contextmanager
    def observed(**options):
        if not options["existing_only"]:
            with saved(**options) as connection:
                yield connection
            return
        connection = None
        creator = threading.get_ident()
        try:
            with saved(**options) as connection:
                identity = (id(connection), creator)
                evidence.opened.append(identity)
                evidence.active.add(identity)
                assert connection.in_transaction
                evidence.reads += 1
                if held is not None and evidence.reads == gate:
                    held.set()
                    release.wait()
                    assert connection.in_transaction
                yield connection
        finally:
            if connection is not None:
                assert threading.get_ident() == creator
                with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                    connection.execute("SELECT 1")
                evidence.closed.append(identity)
                evidence.active.remove(identity)

    monkeypatch.setattr(state, "_purge_discovery_transaction", observed)
    return evidence


def _change_source(change, service, provider, verifier):
    if change == "revision":
        provider.revision += 2
    elif change == "registry":
        service.state_repository = SyncStateRepository(service.state_repository.db_path)
    elif change == "lifecycle":
        verifier._lifecycle = PersonalContextLifecycle(
            state_repository=verifier._lifecycle.state_repository
        )
    elif change == "verifier_registry":
        verifier._lifecycle.state_repository = SyncStateRepository(
            verifier._lifecycle.state_repository.db_path
        )
    elif change == "protector":
        verifier._protector = SimpleNamespace()
    elif change == "state_custody":
        state = verifier._lifecycle.state_repository
        state._purge_receipt_protector = PurgeReceiptProtector(
            state._require_purge_custody()._protector
        )
    elif change == "auth":
        provider.context = SimpleNamespace(
            **{**vars(provider.context), "auth_token": uuid.uuid4().hex}
        )
    elif change == "policy":

        def deny(*, action_id):
            assert action_id == "sync.v2.push.server"
            raise ValueError("disposable_policy_denied")

        service.policy_enforcer = SimpleNamespace(require_allowed=deny)
    else:
        raise AssertionError(change)


@pytest.fixture(autouse=True)
def observed_binding(monkeypatch):
    disposable_key = uuid.uuid4().hex
    context = SimpleNamespace(
        active_server_id="server-1",
        base_url="https://server.example",
        auth_method="api_key",
        auth_token=disposable_key,
        credential_source="keyring",
        server_headers={"X-API-KEY": disposable_key},
    )
    saved_case, saved_begin, saved_seed = owners._case, owners._begin, owners.seed

    def bound_case(canonical):
        value = saved_case(canonical)
        receipt = value[5]
        binding = replace(
            receipt.binding,
            authenticated_principal_id=event_principal_id_from_active_context(context),
        )
        return (*value[:5], replace(receipt, binding=binding))

    def linked_begin(value):
        _link(value[2], value[5].binding)
        return saved_begin(value)

    def bound_seed(control, **options):
        if options.get("domain", "personal_context.record").startswith(
            "personal_context."
        ):
            options["principal"] = event_principal_id_from_active_context(context)
        return saved_seed(control, **options)

    monkeypatch.setattr(owners, "_case", bound_case)
    monkeypatch.setattr(owners, "_begin", linked_begin)
    monkeypatch.setattr(owners, "seed", bound_seed)
    return context


@pytest.fixture
def transport(composition, observed_binding):
    receipt = composition[0][5]
    calls = []

    async def respond(request):
        calls.append(request)
        reply = (
            provider.reply(request)
            if provider.reply is not None
            else httpx.Response(200, json=_ack_response(request))
        )
        return reply if isinstance(reply, httpx.Response) else await reply

    client = TLDWAPIClient(observed_binding.base_url, token=observed_binding.auth_token)
    client._client = httpx.AsyncClient(
        base_url=client.base_url,
        headers=observed_binding.server_headers,
        transport=httpx.MockTransport(respond),
    )
    provider = SimpleNamespace(context=observed_binding, revision=1, reply=None)
    state = RuntimeSourceState(
        active_source="server",
        active_server_id=receipt.binding.server_profile_id,
        server_configured=True,
        server_auth_state="authenticated",
    )
    provider.runtime_context = SimpleNamespace(
        snapshot=lambda: (state, provider.revision)
    )
    provider.get_active_context = lambda: provider.context
    provider.build_client = lambda: client
    service = ServerSyncService.from_server_context_provider(
        provider, state_repository=composition[0][2].state_repository
    )
    return service, client, calls, provider


@pytest.mark.asyncio
async def test_original_exact_live_link_capture_positive(composition, transport):
    service, client, calls, _provider = transport
    try:
        captured = service._capture_purge_context(composition[0][5].binding)
        assert captured[0] is client
        assert calls == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_terminal_restart_ack_needs_no_content_custody(
    composition, transport, monkeypatch
):
    service, client, calls, _provider = transport
    case = composition[0]
    try:
        journal = owners.cleanup(composition)

        def forbidden(*_args, **_options):
            pytest.fail("terminal ACK accessed content custody")

        for protector in (composition[1][3], case[1]):
            for name in ("load", "load_or_create", "replace", "delete"):
                monkeypatch.setattr(protector, name, forbidden)
        for name in ("load", "load_storage_key", "load_or_create_storage_key", "stage"):
            monkeypatch.setattr(composition[4], name, forbidden)
        registry = open_purge_registry(
            data_dir=case[3].canonical_db_path.rsplit("/", 1)[0],
            canonical_db_path=case[3].canonical_db_path,
        )
        verifier = PurgeJournalVerifier(
            lifecycle=registry.lifecycle, receipt_protector=registry.receipt_protector
        )
        response = await service.acknowledge_committed_personal_context_purge(
            receipt=case[5], journal_verifier=verifier
        )
        assert response["device_id"] == case[5].binding.device_id and len(calls) == 1
        assert owners._stored(case) == journal
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_lost_ack_retries_original_journal_without_get(composition, transport):
    service, client, calls, provider = transport
    case = composition[0]
    try:
        journal = owners.cleanup(composition)

        def lost(request):
            raise httpx.ReadError("disposable lost ACK response", request=request)

        provider.reply = lost
        with pytest.raises(APIConnectionError):
            await service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        assert len(calls) == 1 and owners._stored(case) == journal
        provider.reply = None
        await service.acknowledge_committed_personal_context_purge(
            receipt=case[5], journal_verifier=case[4]
        )
        assert len(calls) == 2 and all(r.method == "POST" for r in calls)
        assert calls[0].content == calls[1].content
        assert owners._stored(case) == journal
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [("server_cursor", 13), ("envelope_id", "other"), ("purge_generation", 10)],
)
async def test_changed_receipt_is_not_committed_ack_authority(
    composition, transport, field, value
):
    service, client, calls, _provider = transport
    case = composition[0]
    try:
        journal = owners.cleanup(composition)
        with pytest.raises(PurgeJournalError):
            await service.acknowledge_committed_personal_context_purge(
                receipt=replace(case[5], **{field: value}), journal_verifier=case[4]
            )
        assert calls == [] and owners._stored(case) == journal
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "proof",
    [
        None,
        "unknown",
        SimpleNamespace(
            require_committed=lambda *_a, **_k: pytest.fail("fake proof called")
        ),
    ],
)
async def test_unknown_verifier_never_authorizes_http(composition, transport, proof):
    service, client, calls, _provider = transport
    try:
        with pytest.raises(PurgeJournalError):
            await service.acknowledge_committed_personal_context_purge(
                receipt=composition[0][5], journal_verifier=proof
            )
        assert calls == []
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "revision",
        "registry",
        "lifecycle",
        "verifier_registry",
        "protector",
        "state_custody",
        "auth",
        "policy",
    ],
)
async def test_source_change_after_awaited_proof_prevents_http(
    composition, transport, monkeypatch, change
):
    service, client, calls, provider = transport
    case = composition[0]
    held, release = threading.Event(), threading.Event()
    work = None
    try:
        journal = owners.cleanup(composition)
        saved = case[4].require_committed

        def gated(*args, **options):
            value = saved(*args, **options)
            held.set()
            release.wait()
            return value

        monkeypatch.setattr(case[4], "require_committed", gated)
        work = asyncio.create_task(
            service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        )
        await _wait_for_proof(work, held, release)
        _change_source(change, service, provider, case[4])
        release.set()
        with pytest.raises(ValueError):
            await work
        assert calls == [] and owners._stored(case) == journal
    finally:
        release.set()
        if work is not None and not work.done():
            await work
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "revision",
        "registry",
        "lifecycle",
        "verifier_registry",
        "protector",
        "state_custody",
        "auth",
        "policy",
    ],
)
async def test_post_response_source_change_starts_no_second_proof(
    composition, transport, monkeypatch, change
):
    service, client, calls, provider = transport
    case = composition[0]
    try:
        journal = owners.cleanup(composition)
        proofs = []
        saved = case[4].require_committed

        def observed(*args, **options):
            proofs.append(threading.get_ident())
            return saved(*args, **options)

        monkeypatch.setattr(case[4], "require_committed", observed)

        def changed(request):
            reply = _ack_response(request)
            _change_source(change, service, provider, case[4])
            return httpx.Response(200, json=reply)

        provider.reply = changed
        with pytest.raises(ValueError):
            await service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        assert len(calls) == 1 and len(proofs) == 1
        assert owners._stored(case) == journal
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_legacy_live_link_ack_stays_closed_after_cleanup(composition, transport):
    service, client, calls, _provider = transport
    case = composition[0]
    receipt = case[5]
    try:
        service._capture_purge_context(receipt.binding)
        journal = owners.cleanup(composition)
        assert journal.phase == "keys_removed" and all(
            t.deleted for t in journal.custody_targets
        )
        assert (
            case[4].require_committed(receipt, allowed_phases=("keys_removed",))
            == journal
        )
        assert (
            case[2].state_repository.get_personal_context_link_state(
                server_profile_id=receipt.binding.server_profile_id,
                authenticated_principal_id=receipt.binding.authenticated_principal_id,
            )
            is None
        )
        with pytest.raises(ValueError, match="personal_context_purge_link_mismatch"):
            await service._ack_v2_personal_context_purge(
                receipt=receipt, applied_at=journal.applied_at
            )
        assert calls == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_committed_cleanup_sends_exact_ack_without_mutable_link(
    composition, transport
):
    service, client, calls, _provider = transport
    case = composition[0]
    receipt = case[5]
    try:
        journal = owners.cleanup(composition)
        assert journal.phase == "keys_removed" and all(
            t.deleted for t in journal.custody_targets
        )
        assert (
            case[4].require_committed(receipt, allowed_phases=("keys_removed",))
            == journal
        )
        assert (
            case[2].state_repository.get_personal_context_link_state(
                server_profile_id=receipt.binding.server_profile_id,
                authenticated_principal_id=receipt.binding.authenticated_principal_id,
            )
            is None
        )
        response = await service.acknowledge_committed_personal_context_purge(
            receipt=receipt, journal_verifier=case[4]
        )
        assert response["device_id"] == receipt.binding.device_id
        assert len(calls) == 1 and calls[0].method == "POST"
        body = json.loads(calls[0].content)
        assert body["dataset_id"] == receipt.binding.dataset_id
        assert body["device_id"] == receipt.binding.device_id
        assert body["domain_acks"] == [
            {
                "domain": "personal_context.purge",
                "through_server_sequence": receipt.server_cursor,
                "adapter_version": 1,
                "applied_at": journal.applied_at,
                "idempotency_key": receipt.ack_idempotency_key,
            }
        ]
        assert owners._stored(case) == journal
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_received_journal_is_not_cleanup_ack_authority(composition, transport):
    service, client, calls, _provider = transport
    case = composition[0]
    try:
        assert owners._stored(case).phase == "received"
        with pytest.raises(PurgeJournalError):
            await service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        assert calls == []
        assert not composition[1][3].is_empty
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", ["admission", "post_response"])
async def test_repeated_cancel_settles_original_live_sql_on_creator(
    composition, transport, monkeypatch, interval
):
    service, client, calls, provider = transport
    case = composition[0]
    held, release = threading.Event(), threading.Event()
    work = None
    try:
        journal = owners.cleanup(composition)
        evidence = _observe_native_proof(
            case[2].state_repository,
            monkeypatch,
            held=held if interval == "admission" else None,
            release=release,
        )

        if interval == "post_response":

            def hold_after_response(request):
                _observe_native_proof(
                    case[2].state_repository,
                    monkeypatch,
                    held=held,
                    release=release,
                )
                return httpx.Response(200, json=_ack_response(request))

            provider.reply = hold_after_response

        work = asyncio.create_task(
            service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        )
        await _wait_for_proof(work, held, release)
        assert evidence.active
        for _attempt in range(3):
            work.cancel()
            await asyncio.sleep(0)
            assert not work.done()
        assert len(calls) == (0 if interval == "admission" else 1)
        independent = PersonalContextLifecycle(
            state_repository=case[2].state_repository, timeout=0
        )
        with pytest.raises(PersonalContextLifecycleBusy), independent.mutation(case[3]):
            pytest.fail("exclusive mutation borrowed the live proof worker")
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert evidence.opened and evidence.opened == evidence.closed
        assert not evidence.active
        assert all(
            creator != threading.get_ident() for _identity, creator in evidence.closed
        )
        with independent.mutation(case[3]):
            assert owners._stored(case) == journal
    finally:
        release.set()
        if work is not None and not work.done():
            try:
                await work
            except asyncio.CancelledError:
                pass
        await client.close()


@pytest.mark.asyncio
async def test_actual_http_has_no_sql_or_exclusive_purge_guard(
    composition, transport, monkeypatch
):
    service, client, calls, provider = transport
    case = composition[0]
    try:
        journal = owners.cleanup(composition)
        evidence = _observe_native_proof(case[2].state_repository, monkeypatch)

        async def observed(request):
            assert evidence.opened and evidence.opened == evidence.closed
            assert not evidence.active
            assert all(
                creator != threading.get_ident()
                for _identity, creator in evidence.closed
            )

            async def distinct_holder():
                assert asyncio.current_task() is not ack_task
                with PersonalContextLifecycle(
                    state_repository=case[2].state_repository, timeout=0
                ).mutation(case[3]):
                    return True

            ack_task = asyncio.current_task()
            assert await asyncio.create_task(distinct_holder())
            return httpx.Response(200, json=_ack_response(request))

        provider.reply = observed
        await service.acknowledge_committed_personal_context_purge(
            receipt=case[5], journal_verifier=case[4]
        )
        assert len(calls) == 1 and evidence.opened == evidence.closed
        assert not evidence.active and owners._stored(case) == journal
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "revision",
        "registry",
        "lifecycle",
        "verifier_registry",
        "protector",
        "state_custody",
    ],
)
async def test_source_change_during_post_response_proof_refuses_result(
    composition, transport, monkeypatch, change
):
    service, client, calls, provider = transport
    case = composition[0]
    held, release = threading.Event(), threading.Event()
    work = None
    try:
        journal = owners.cleanup(composition)
        saved = case[4].require_committed
        proofs = []

        def gated(*args, **options):
            value = saved(*args, **options)
            proofs.append(value)
            if len(proofs) == 2:
                held.set()
                release.wait()
            return value

        monkeypatch.setattr(case[4], "require_committed", gated)
        work = asyncio.create_task(
            service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        )
        await _wait_for_proof(work, held, release)
        _change_source(change, service, provider, case[4])
        release.set()
        with pytest.raises(ValueError, match="personal_context_purge_context_changed"):
            await work
        assert len(calls) == 1 and len(proofs) == 2
        assert owners._stored(case) == journal
    finally:
        release.set()
        if work is not None and not work.done():
            await work
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("through_server_sequence", 13),
        ("adapter_version", 2),
        ("applied_at", "2026-10-01T00:00:00+00:00"),
        ("idempotency_key", "other"),
        ("device_id", "other"),
    ],
)
async def test_bad_ack_echo_never_publishes_success(
    composition, transport, field, value
):
    service, client, calls, provider = transport
    case = composition[0]
    try:
        journal = owners.cleanup(composition)

        def changed(request):
            reply = _ack_response(request)
            reply["domain_acks"]["personal_context.purge"][field] = value
            return httpx.Response(200, json=reply)

        provider.reply = changed
        with pytest.raises(ValueError, match="personal_context_purge_ack_mismatch"):
            await service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        assert len(calls) == 1 and owners._stored(case) == journal
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_corrupted_committed_proof_has_zero_http(composition, transport):
    service, client, calls, _provider = transport
    case = composition[0]
    try:
        owners.cleanup(composition)
        with case[2].state_repository.transaction() as connection:
            connection.execute(
                "UPDATE personal_context_purge_journals SET sealed_journal = X'00'"
            )
        with pytest.raises(PurgeJournalError):
            await service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        assert calls == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_missing_receipt_custody_has_zero_http_and_is_not_recreated(
    composition, transport, monkeypatch
):
    service, client, calls, _provider = transport
    case = composition[0]
    try:
        owners.cleanup(composition)
        custody = case[2].receipt_protector
        reference = custody.key_reference(case[5].binding)
        custody._protector.delete(reference)
        with pytest.raises(ProfileLockedError):
            custody._protector.load(reference)

        def forbidden(*_args, **_options):
            pytest.fail("missing receipt custody was recreated")

        for name in ("load_or_create", "replace"):
            monkeypatch.setattr(custody._protector, name, forbidden)
        with pytest.raises(PurgeJournalError):
            await service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        assert calls == []
        with pytest.raises(ProfileLockedError):
            custody._protector.load(reference)
        with pytest.raises(PurgeJournalError):
            case[4].require_committed(case[5], allowed_phases=("keys_removed",))
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_foreign_registry_has_zero_http(composition, transport, tmp_path):
    service, client, calls, _provider = transport
    case = composition[0]
    try:
        journal = owners.cleanup(composition)
        service.state_repository = SyncStateRepository(tmp_path / "foreign-sync.db")
        with pytest.raises(PurgeJournalError):
            await service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=case[4]
            )
        assert calls == [] and owners._stored(case) == journal
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_cooperating_acknowledged_phase_progression_is_valid(
    composition, transport
):
    service, client, calls, provider = transport
    case = composition[0]
    try:
        journal = owners.cleanup(composition)
        progressed = replace(journal, phase="acknowledged")

        def cooperate(request):
            with case[2].lifecycle.mutation(case[3]):
                case[2].state_repository.advance_personal_context_purge(
                    receipt=case[5],
                    expected_phase="keys_removed",
                    phase="acknowledged",
                    sealed_journal=case[2].receipt_protector.seal(progressed),
                )
            return httpx.Response(200, json=_ack_response(request))

        provider.reply = cooperate
        await service.acknowledge_committed_personal_context_purge(
            receipt=case[5], journal_verifier=case[4]
        )
        assert len(calls) == 1 and owners._stored(case) == progressed
        assert progressed.applied_at == journal.applied_at
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind", ["cached_lifecycle", "unknown_protector", "detached_protector"]
)
async def test_unsupported_initial_collaborators_cannot_supply_ack_authority(
    composition, transport, kind
):
    service, client, calls, _provider = transport
    case = composition[0]
    try:
        original = (
            owners.cleanup(composition)
            if kind == "detached_protector"
            else owners._complete(case, interviews=composition[3])
        )
        assert original.phase == (
            "keys_removed" if kind == "detached_protector" else "received"
        )
        assert composition[1][3].is_empty == (kind == "detached_protector")
        uncommitted = replace(
            original,
            phase="keys_removed",
            custody_targets=tuple(
                replace(target, deleted=True) for target in original.custody_targets
            ),
        )
        lifecycle, protector = case[2].lifecycle, case[2].receipt_protector
        if kind == "cached_lifecycle":
            record = PersonalContextPurgeJournalRecord(
                case[5].binding, protector.seal(uncommitted)
            )
            lifecycle = SimpleNamespace(
                state_repository=case[2].state_repository,
                mutation=lifecycle.mutation,
                committed_records=lambda _owner: (record,),
            )
        elif kind == "unknown_protector":
            protector = SimpleNamespace(open=lambda *_args, **_options: uncommitted)
        else:
            protector = PurgeReceiptProtector(protector._protector)
        verifier = PurgeJournalVerifier(
            lifecycle=lifecycle, receipt_protector=protector
        )
        refusal = None
        try:
            await service.acknowledge_committed_personal_context_purge(
                receipt=case[5], journal_verifier=verifier
            )
        except PurgeJournalError as error:
            refusal = error
        assert not calls, (
            f"unsupported {kind} emitted {len(calls)} ACKs from unbound construction"
        )
        assert isinstance(refusal, PurgeJournalError)
        assert owners._stored(case) == original
        assert composition[1][3].is_empty == (kind == "detached_protector")
    finally:
        await client.close()
