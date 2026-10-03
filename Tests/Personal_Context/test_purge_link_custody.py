"""Ordinary link custody shares the real canonical installation admission."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import keyring
import pytest

from Tests.Personal_Context.installation import receipt_passphrase
from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
from Tests.Personal_Context.test_purge_lifecycle import lifecycle
from Tests.Sync_Interop.test_personal_context_dispatcher import SCOPE, _dependencies
from Tests.Sync_Interop.test_personal_context_first_link import (
    FakeFirstLinkSync,
    FakeServerSync,
    FakeWrappingProvider,
)
from Tests.Sync_Interop.test_personal_context_purge_cleanup import commit
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycleBusy
from tldw_chatbook.Personal_Context.link_key_custody import (
    KeyringPersonalContextLinkKeyCustodian,
)
from tldw_chatbook.Personal_Context.link_service import (
    PersonalContextLinkService,
    staged_link_recovery_operation,
)
from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository


class SecureTestKeyring:
    """Disposable OS-backend double, exercising the real custodian methods."""

    priority = 1

    def __init__(self):
        self.values = {}
        self.calls = []

    def get_password(self, service, name):
        self.calls.append(("get", name))
        return self.values.get((service, name))

    def set_password(self, service, name, value):
        self.calls.append(("set", name))
        self.values[(service, name)] = value

    def delete_password(self, service, name):
        self.calls.append(("delete", name))
        self.values.pop((service, name), None)


SecureTestKeyring.__module__ = "keyring.backends.macOS"


def bind_link_backend(monkeypatch, backend):
    """Inject only external storage; preserve the actual custody type/validation."""

    initialize = KeyringPersonalContextLinkKeyCustodian.__init__

    def initialize_test_backend(self, keyring_backend=None):
        initialize(self, backend if keyring_backend is None else keyring_backend)

    monkeypatch.setattr(
        KeyringPersonalContextLinkKeyCustodian, "__init__", initialize_test_backend
    )


def owners(tmp_path):
    _outbox, state, _adapter, profile = _dependencies(tmp_path)
    backend = SecureTestKeyring()
    custodian = KeyringPersonalContextLinkKeyCustodian(backend)
    link = state.get_personal_context_link_state(
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )
    key_binding = PersonalContextLinkService._key_binding(link)
    custodian.stage(
        **key_binding, integrity_key=profile._repo()._require_keys().integrity_key
    )
    storage_key = custodian.load_or_create_storage_key(**key_binding)
    backend.calls.clear()
    coordinator = PersonalContextLinkService(
        personal_context_service=profile,
        server_sync_service=None,
        state_repository=state,
        wrapping_key_provider=None,
        key_custodian=custodian,
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
        display_name="test",
    )
    return profile, state, link, backend, custodian, coordinator, storage_key


def fence(profile, state):
    link = replace(
        binding(
            profile._repo().db_path,
            profile=profile.get_manifest().profile_id,
            server=SCOPE["server_profile_id"],
        ),
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
        integrity_key_id="pc-key-1",
        linked_generation=0,
    )
    return commit((state, state._purge_receipt_protector, journal(receipt(link)), None))


def runtime_app(profile, state, storage_key):
    keys = {"dataset-1": storage_key, "notes-dataset": b"n" * 32}
    runtime = LocalFirstSyncService(
        server_service=None,
        state_repository=state,
        local_store=None,
        dataset_keys=keys,
        personal_context_service=profile,
        personal_context_outbox_dispatcher="old-dispatcher",
    )
    runtime.personal_context_dataset_id = "dataset-1"
    return SimpleNamespace(
        sync_state_repository=state,
        sync_v2_dataset_keys=keys,
        local_first_sync_service=runtime,
        get_personal_context_service=lambda **_kwargs: profile,
    )


def reload_runtime(app):
    TldwCli._load_personal_context_sync_runtime(
        app,
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )


def test_completed_cleanup_refuses_purge_before_custody_io(tmp_path):
    profile, state, link, backend, _custodian, coordinator, _key = owners(tmp_path)
    fence(profile, state)
    with pytest.raises(ProfileLockedError):
        coordinator._cleanup_complete(link)
    assert backend.calls == []


def test_failed_runtime_reload_retires_only_owned_personal_context_cache(
    tmp_path, monkeypatch
):
    profile, state, _link, backend, custodian, _coordinator, key = owners(tmp_path)
    app = runtime_app(profile, state, key)
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.link_key_custody.KeyringPersonalContextLinkKeyCustodian",
        lambda: custodian,
    )
    fence(profile, state)
    with pytest.raises(ProfileLockedError):
        reload_runtime(app)
    assert (
        backend.calls,
        app.local_first_sync_service.personal_context_service,
        app.local_first_sync_service.personal_context_outbox_dispatcher,
        app.sync_v2_dataset_keys,
    ) == ([], None, None, {"notes-dataset": b"n" * 32})


@pytest.mark.parametrize("entry", ["cleanup", "runtime", "recovery"])
@pytest.mark.parametrize("damage", ["pending", "terminal", "corrupt", "missing"])
def test_path_first_registry_rejection_precedes_all_custody_reads(
    tmp_path, monkeypatch, entry, damage
):
    profile, state, link, backend, custodian, coordinator, key = owners(tmp_path)
    app = runtime_app(profile, state, key)
    if entry == "recovery":
        with sqlite3.connect(state.db_path) as connection:
            connection.execute(
                "UPDATE personal_context_link_state SET state='applying'"
            )
        link = state.get_personal_context_link_state(
            server_profile_id=SCOPE["server_profile_id"],
            authenticated_principal_id=SCOPE["authenticated_principal_id"],
        )
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.link_key_custody.KeyringPersonalContextLinkKeyCustodian",
        lambda: custodian,
    )
    if damage == "missing":
        state.close()
        state.db_path.unlink()
    else:
        guard, _verifier, value = fence(profile, state)
        if damage == "corrupt":
            with sqlite3.connect(state.db_path) as connection:
                connection.execute(
                    "UPDATE personal_context_purge_journals SET sealed_journal=?",
                    (b"broken",),
                )
        elif damage == "terminal":
            with guard.mutation(value.receipt.binding.owner):
                for phase in (
                    "canonical_removed",
                    "drafts_removed",
                    "sync_removed",
                    "keys_removed",
                    "acknowledged",
                ):
                    previous = value.phase
                    value = replace(
                        value,
                        phase=phase,
                        custody_targets=tuple(
                            replace(target, deleted=True)
                            for target in value.custody_targets
                        ),
                    )
                    state.advance_personal_context_purge(
                        receipt=value.receipt,
                        expected_phase=previous,
                        phase=phase,
                        sealed_journal=state._purge_receipt_protector.seal(value),
                    )
    with pytest.raises(ProfileLockedError):
        if entry == "cleanup":
            coordinator._cleanup_complete(link)
        elif entry == "runtime":
            reload_runtime(app)
        else:
            with staged_link_recovery_operation(
                profile._repo().db_path,
                state,
                link,
                receipt_passphrase_provider=receipt_passphrase,
            ):
                custodian.load(**coordinator._key_binding(link))
    assert backend.calls == []
    if damage == "missing":
        assert not state.db_path.exists()


@pytest.mark.parametrize("damage", ["binding", "owner", "registry"])
def test_stale_owner_or_binding_cannot_touch_custody(tmp_path, damage):
    profile, state, link, backend, _custodian, coordinator, _key = owners(tmp_path)
    if damage == "binding":
        with sqlite3.connect(state.db_path) as connection:
            connection.execute(
                "UPDATE personal_context_link_state SET key_record_id='other'"
            )
    elif damage == "owner":
        profile.remove_local_profile(confirm_only_copy=True)
        profile.start_fresh_profile()
    else:
        other = SyncStateRepository(tmp_path / "other-sync.db")
        other.list_sync_v2_profile_states()
        with closing(sqlite3.connect(state.db_path)) as source:
            source.backup(other._get_connection())
        coordinator._state = other
    try:
        with pytest.raises(ProfileLockedError):
            coordinator._cleanup_complete(link)
        assert backend.calls == []
    finally:
        if damage == "registry":
            other.close()


@pytest.mark.parametrize("held", ["custody", "cache"])
def test_admitted_runtime_load_drains_before_another_owner_can_purge(
    tmp_path, monkeypatch, held
):
    profile, state, _link, _backend, custodian, _coordinator, key = owners(tmp_path)
    app = runtime_app(profile, state, key)
    entered, release = threading.Event(), threading.Event()
    original = custodian.load_storage_key

    def pause():
        entered.set()
        assert release.wait(15)

    if held == "custody":

        def load(**binding):
            pause()
            assert profile._repo()._operation_local.transaction_depth == 0
            return original(**binding)

        monkeypatch.setattr(custodian, "load_storage_key", load)
    else:

        class PausedCache(dict):
            def __setitem__(self, dataset, value):
                pause()
                super().__setitem__(dataset, value)

        cache = PausedCache(app.sync_v2_dataset_keys)
        app.sync_v2_dataset_keys = cache
        app.local_first_sync_service.dataset_keys = cache
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.link_key_custody.KeyringPersonalContextLinkKeyCustodian",
        lambda: custodian,
    )
    contender = lifecycle(state, timeout=0)
    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(reload_runtime, app)
        try:
            assert entered.wait(15)
            with (
                pytest.raises(PersonalContextLifecycleBusy),
                contender.mutation(profile._repo()._owner),
            ):
                pytest.fail("custody/cache publication must retain admission")
        finally:
            release.set()
        future.result(timeout=15)
    with contender.mutation(profile._repo()._owner):
        pass
    assert app.sync_v2_dataset_keys == {"dataset-1": key, "notes-dataset": b"n" * 32}


def test_partial_cache_publication_failure_retires_owned_key(tmp_path, monkeypatch):
    profile, state, _link, _backend, custodian, _coordinator, key = owners(tmp_path)
    app = runtime_app(profile, state, key)
    contender = lifecycle(state, timeout=0)

    class FailedCache(dict):
        failed = False

        def __setitem__(self, dataset, value):
            super().__setitem__(dataset, value)
            self.failed = True
            raise RuntimeError("cache publication failed")

        def pop(self, dataset, default=None):
            if self.failed:
                with ThreadPoolExecutor(max_workers=1) as workers:

                    def blocked():
                        with (
                            pytest.raises(PersonalContextLifecycleBusy),
                            contender.mutation(profile._repo()._owner),
                        ):
                            pytest.fail(
                                "failed publication cleanup must retain admission"
                            )

                    workers.submit(blocked).result(timeout=15)
            return super().pop(dataset, default)

    cache = FailedCache(app.sync_v2_dataset_keys)
    app.sync_v2_dataset_keys = cache
    app.local_first_sync_service.dataset_keys = cache
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.link_key_custody.KeyringPersonalContextLinkKeyCustodian",
        lambda: custodian,
    )
    with pytest.raises(RuntimeError, match="cache publication failed"):
        reload_runtime(app)
    assert (cache, app.local_first_sync_service.personal_context_service) == (
        {"notes-dataset": b"n" * 32},
        None,
    )


@pytest.mark.asyncio
async def test_real_first_link_admits_stage_activation_and_releases_before_await(
    tmp_path, monkeypatch
):
    profile, state, _link, backend, custodian, coordinator, _key = owners(tmp_path)
    # This disposable installation starts unlinked; production never drops receipts.
    with sqlite3.connect(state.db_path) as connection:
        connection.execute("DELETE FROM personal_context_link_state")
    coordinator._wrapping = FakeWrappingProvider()
    coordinator._first_link_sync = FakeFirstLinkSync()
    contender = lifecycle(state, timeout=0)

    class Server(FakeServerSync):
        async def complete_personal_context_link(self, **kwargs):
            with ThreadPoolExecutor(max_workers=1) as workers:

                def admitted():
                    with contender.mutation(profile._repo()._owner):
                        return True

                assert workers.submit(admitted).result(timeout=15)
            return await super().complete_personal_context_link(**kwargs)

    coordinator._server = Server()
    original = custodian.stage

    def stage(**arguments):
        assert profile._repo()._operation_local.transaction_depth == 0
        with ThreadPoolExecutor(max_workers=1) as workers:

            def blocked():
                with (
                    pytest.raises(PersonalContextLifecycleBusy),
                    contender.mutation(profile._repo()._owner),
                ):
                    pytest.fail("stage must retain admission")

            workers.submit(blocked).result(timeout=15)
        original(**arguments)

    monkeypatch.setattr(custodian, "stage", stage)
    plan = await coordinator.plan()
    assert plan.required_decision_ids == ()
    decisions = {}
    result = await coordinator.apply(plan.plan_id, decisions)
    assert result.profile_id == "profile-server"
    assert backend.calls
    assert await coordinator.resume() == result


@pytest.mark.asyncio
async def test_first_link_partial_activation_clears_new_cache_ownership(tmp_path):
    profile, state, _link, _backend, _custodian, coordinator, key = owners(tmp_path)
    app = runtime_app(profile, state, key)
    runtime = app.local_first_sync_service
    runtime.personal_context_dataset_id = None
    runtime.dataset_keys.pop("dataset-1")
    coordinator._local_first_sync = runtime

    def activate(dataset, value):
        runtime.dataset_keys[dataset] = value
        raise RuntimeError("partial activation failed")

    coordinator._first_link_sync = SimpleNamespace(activate_storage_key=activate)
    with sqlite3.connect(state.db_path) as connection:
        connection.execute(
            "UPDATE personal_context_link_state SET state='local_rebaseline_complete'"
        )
    link = state.get_personal_context_link_state(
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )
    with pytest.raises(RuntimeError, match="partial activation failed"):
        await coordinator._complete(link)
    assert (runtime.dataset_keys, runtime.personal_context_service) == (
        {"notes-dataset": b"n" * 32},
        None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["unwrap", "stage", "apply"])
async def test_real_provisional_failure_preserves_canonical_owner_and_cleans_stage(
    tmp_path, monkeypatch, failure
):
    profile, state, _link, _backend, custodian, coordinator, _key = owners(tmp_path)
    original_profile = profile.get_manifest().profile_id
    with sqlite3.connect(state.db_path) as connection:
        connection.execute("DELETE FROM personal_context_link_state")
    coordinator._wrapping = FakeWrappingProvider()
    coordinator._server = FakeServerSync()
    coordinator._first_link_sync = FakeFirstLinkSync()
    plan = await coordinator.plan()
    original_stage = custodian.stage

    def fail(*_args, **arguments):
        if failure == "stage":
            original_stage(**arguments)
        raise RuntimeError("provisional failure")

    target, method = {
        "unwrap": (coordinator._wrapping, "unwrap_integrity_key"),
        "stage": (custodian, "stage"),
        "apply": (profile, "apply_reviewed_link"),
    }[failure]
    monkeypatch.setattr(target, method, fail)
    with pytest.raises(RuntimeError, match="provisional failure"):
        await coordinator.apply(plan.plan_id, {})
    link = state.get_personal_context_link_state(
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )
    assert (
        link["state"],
        profile.get_manifest().profile_id,
        profile.first_link_freeze_plan_id(),
    ) == ("attention_required", original_profile, None)
    with pytest.raises(ValueError, match="binding_mismatch"):
        custodian.load(**coordinator._key_binding(link))


@pytest.mark.asyncio
async def test_real_review_is_rejected_before_stage_after_purge(tmp_path):
    profile, state, _link, backend, _custodian, coordinator, _key = owners(tmp_path)
    with sqlite3.connect(state.db_path) as connection:
        connection.execute("DELETE FROM personal_context_link_state")
    coordinator._wrapping = FakeWrappingProvider()
    coordinator._server = FakeServerSync()
    coordinator._first_link_sync = FakeFirstLinkSync()
    plan = await coordinator.plan()
    fence(profile, state)
    backend.calls.clear()
    with pytest.raises(ProfileLockedError):
        await coordinator.apply(plan.plan_id, {})
    assert backend.calls == []


def test_failed_completed_resume_retires_cached_runtime(tmp_path):
    profile, state, link, _backend, _custodian, coordinator, key = owners(tmp_path)
    runtime = runtime_app(profile, state, key).local_first_sync_service
    coordinator._local_first_sync = runtime
    fence(profile, state)
    with pytest.raises(ProfileLockedError):
        coordinator._cleanup_complete(link)
    assert (runtime.personal_context_service, runtime.dataset_keys) == (
        None,
        {"notes-dataset": b"n" * 32},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fenced", [False, True])
async def test_actual_app_recovers_staged_activation_only_under_path_admission(
    tmp_path, monkeypatch, fenced
):
    from tldw_chatbook.Personal_Context import bootstrap, link_key_custody, link_service
    from tldw_chatbook.Personal_Context.repository import (
        ProfileKeyActivationPendingError,
    )

    # Receipt custody uses the genuine OS interface against one disposable backend.
    receipt_backend = SecureTestKeyring()
    monkeypatch.setattr(keyring, "get_keyring", lambda: receipt_backend)
    profile, state, _link, backend, _custodian, coordinator, key = owners(tmp_path)
    repository = profile._repo()
    profile.set_runtime_enabled(True)
    protector = repository._protector
    original_replace = protector.replace
    fail_once = True

    def replace_keys(reference, material):
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise ProfileLockedError("activation interrupted")
        original_replace(reference, material)

    monkeypatch.setattr(protector, "replace", replace_keys)
    with sqlite3.connect(state.db_path) as connection:
        connection.execute("DELETE FROM personal_context_link_state")
    coordinator._wrapping = FakeWrappingProvider()
    coordinator._server = FakeServerSync()
    plan = await coordinator.plan()
    with pytest.raises(ProfileKeyActivationPendingError):
        await coordinator.apply(plan.plan_id, {})
    link = state.get_personal_context_link_state(
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )
    if fenced:
        target = replace(
            binding(
                repository.db_path,
                profile=link["profile_id"],
                server=link["server_profile_id"],
            ),
            authenticated_principal_id=link["authenticated_principal_id"],
            integrity_key_id=link["integrity_key_id"],
            linked_generation=0,
        )
        commit((state, state._purge_receipt_protector, journal(receipt(target)), None))
    backend.calls.clear()
    contender = lifecycle(state, timeout=0)
    original_load = KeyringPersonalContextLinkKeyCustodian.load

    def load(self, **arguments):
        assert not state._get_connection().in_transaction
        with ThreadPoolExecutor(max_workers=1) as workers:

            def blocked():
                with (
                    pytest.raises(PersonalContextLifecycleBusy),
                    contender.mutation(repository._owner),
                ):
                    pytest.fail("interrupted recovery must retain path admission")

            workers.submit(blocked).result(timeout=15)
        return original_load(self, **arguments)

    monkeypatch.setattr(KeyringPersonalContextLinkKeyCustodian, "load", load)
    bind_link_backend(monkeypatch, backend)
    monkeypatch.setattr(
        link_key_custody,
        "KeyringPersonalContextWrappingKeyProvider",
        lambda: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.paths.get_personal_context_db_path",
        lambda: repository.db_path,
    )
    real_bootstrap = bootstrap.bootstrap_personal_context_service
    monkeypatch.setattr(
        bootstrap,
        "bootstrap_personal_context_service",
        lambda **kwargs: real_bootstrap(
            db_path=repository.db_path,
            key_protector=protector,
            receipt_passphrase_provider=receipt_passphrase,
            **kwargs,
        ),
    )

    class Coordinator(PersonalContextLinkService):
        def __init__(self, **kwargs):
            super().__init__(first_link_sync=FakeFirstLinkSync(), **kwargs)

    monkeypatch.setattr(link_service, "PersonalContextLinkService", Coordinator)
    app = runtime_app(profile, state, key)
    app.server_sync_service = coordinator._server
    app._server_notification_event_scope = lambda: {
        "server_profile_id": SCOPE["server_profile_id"],
        "authenticated_principal_id": SCOPE["authenticated_principal_id"],
    }
    app.get_personal_context_service = lambda **_kwargs: getattr(
        app, "_personal_context_service", profile
    )
    notices = []
    app.notify = lambda message, **kwargs: notices.append(
        (message, kwargs.get("severity"))
    )
    app._reload_personal_context_settings_panel = lambda: None
    await TldwCli._run_personal_context_link(app)
    if fenced:
        assert backend.calls == []
        assert notices[-1][1] == "error"
    else:
        assert notices == [("Profile link completed.", None)]
        assert (
            app._personal_context_service.get_manifest().profile_id == "profile-server"
        )
        assert (
            state.get_personal_context_link_state(
                server_profile_id=SCOPE["server_profile_id"],
                authenticated_principal_id=SCOPE["authenticated_principal_id"],
            )["state"]
            == "complete"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["cleanup", "runtime", "attention"])
async def test_same_profile_rebaseline_cannot_borrow_an_old_links_key_epoch(
    tmp_path, monkeypatch, entry
):
    from tldw_chatbook.Personal_Context.reconciliation import (
        CanonicalBootstrapSnapshot,
        build_reconciliation_plan,
    )

    profile, state, link, backend, custodian, coordinator, key = owners(tmp_path)
    manifest, scopes, records, proposals, bindings = profile.first_link_snapshot()
    response = await FakeServerSync().bootstrap_personal_context_link()
    response["manifest"] = manifest.model_dump(mode="json")
    response["scopes"][0]["profile_id"] = manifest.profile_id
    response["integrity_key_id"] = "pc-key-2"
    response["key_record_id"] = "key-record-2"
    remote = CanonicalBootstrapSnapshot.from_response(response)
    plan = build_reconciliation_plan(
        local_manifest=manifest,
        local_scopes=scopes,
        local_records=records,
        local_proposals=proposals,
        remote=remote,
        local_workspace_bindings=bindings,
    )
    profile.acquire_first_link_freeze(
        plan_id=plan.plan_id, snapshot_token=plan.local_snapshot_token
    )
    result = profile.apply_reviewed_link(
        plan=plan,
        remote=remote,
        decisions={},
        integrity_key=b"r" * 32,
    )
    profile.clear_first_link_rebaseline_commit(
        plan_id=plan.plan_id,
        target_profile_id=manifest.profile_id,
        target_integrity_key_id=remote.integrity_key_id,
        target_key_record_id=remote.key_record_id,
        target_purge_generation=0,
        rebaseline_version=result["rebaseline_version"],
    )
    profile.release_first_link_freeze(plan_id=plan.plan_id)
    assert profile._repo().current_key_version() != link["rebaseline_version"]
    assert (
        profile.get_manifest().profile_id,
        profile.get_manifest().purge_generation,
    ) == (
        link["profile_id"],
        link["purge_generation"],
    )
    backend.calls.clear()
    if entry == "attention":
        with sqlite3.connect(state.db_path) as connection:
            connection.execute(
                "UPDATE personal_context_link_state SET state='attention_required'"
            )
        link = state.get_personal_context_link_state(
            server_profile_id=SCOPE["server_profile_id"],
            authenticated_principal_id=SCOPE["authenticated_principal_id"],
        )
        assert coordinator._delete_staged_key(link, original_error=None) is False
    else:
        monkeypatch.setattr(
            "tldw_chatbook.Personal_Context.link_key_custody.KeyringPersonalContextLinkKeyCustodian",
            lambda: custodian,
        )
        with pytest.raises(ProfileLockedError):
            if entry == "cleanup":
                coordinator._cleanup_complete(link)
            else:
                reload_runtime(runtime_app(profile, state, key))
    assert backend.calls == []


@pytest.mark.parametrize("damage", ["replacement", "foreign_freeze"])
def test_staged_recovery_requires_current_canonical_apply_evidence(tmp_path, damage):
    from tldw_chatbook.Personal_Context.reconciliation import _snapshot_token

    profile, state, _link, backend, custodian, coordinator, _key = owners(tmp_path)
    if damage == "replacement":
        profile.remove_local_profile(confirm_only_copy=True)
        profile.start_fresh_profile()
    else:
        profile.acquire_first_link_freeze(
            plan_id="foreign-plan",
            snapshot_token=_snapshot_token(*profile.first_link_snapshot()),
        )
    with sqlite3.connect(state.db_path) as connection:
        connection.execute("UPDATE personal_context_link_state SET state='applying'")
    link = state.get_personal_context_link_state(
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )
    with (
        pytest.raises(ProfileLockedError),
        staged_link_recovery_operation(
            profile._repo().db_path,
            state,
            link,
            receipt_passphrase_provider=receipt_passphrase,
        ),
    ):
        custodian.load(**coordinator._key_binding(link))
    assert backend.calls == []


def test_completed_failure_retirement_stays_serialized_with_runtime_reload(
    tmp_path, monkeypatch
):
    profile, state, link, _backend, custodian, coordinator, key = owners(tmp_path)
    app = runtime_app(profile, state, key)
    runtime = app.local_first_sync_service
    coordinator._local_first_sync = runtime
    entered, release = threading.Event(), threading.Event()
    original_retire = runtime.invalidate_personal_context_runtime

    def retire():
        entered.set()
        assert release.wait(15)
        original_retire()

    def fail_delete(**_binding):
        raise ProfileLockedError("cleanup failed")

    monkeypatch.setattr(runtime, "invalidate_personal_context_runtime", retire)
    monkeypatch.setattr(custodian, "delete", fail_delete)
    contender = lifecycle(state, timeout=0)
    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(coordinator._cleanup_complete, link)
        try:
            assert entered.wait(15)
            with (
                pytest.raises(PersonalContextLifecycleBusy),
                contender.mutation(profile._repo()._owner),
            ):
                pytest.fail("failure retirement must serialize with reload publication")
        finally:
            release.set()
        with pytest.raises(ProfileLockedError, match="cleanup failed"):
            future.result(timeout=15)
    assert runtime.personal_context_service is None


@pytest.mark.asyncio
async def test_switching_dataset_retires_previous_owned_key_before_partial_activation(
    tmp_path,
):
    profile, state, _link, _backend, _custodian, coordinator, key = owners(tmp_path)
    app = runtime_app(profile, state, key)
    runtime = app.local_first_sync_service

    class FailedCache(dict):
        def __setitem__(self, dataset, value):
            super().__setitem__(dataset, value)
            raise RuntimeError("cache activation failed")

    runtime.dataset_keys = FailedCache(
        {"old-pc-dataset": key, "notes-dataset": b"n" * 32}
    )
    runtime.personal_context_dataset_id = "old-pc-dataset"
    coordinator._local_first_sync = runtime
    with sqlite3.connect(state.db_path) as connection:
        connection.execute(
            "UPDATE personal_context_link_state SET state='local_rebaseline_complete'"
        )
    link = state.get_personal_context_link_state(
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )
    with pytest.raises(RuntimeError, match="cache activation failed"):
        await coordinator._complete(link)
    assert runtime.dataset_keys == {"notes-dataset": b"n" * 32}


def test_locked_reload_facade_retires_cached_owner_without_borrowing_admission(
    tmp_path,
):
    from tldw_chatbook.Personal_Context.service import PersonalContextService

    profile, state, _link, backend, _custodian, _coordinator, key = owners(tmp_path)
    app = runtime_app(profile, state, key)
    app.get_personal_context_service = lambda **_kwargs: PersonalContextService.locked()
    with pytest.raises(ProfileLockedError):
        reload_runtime(app)
    assert backend.calls == []
    assert app.sync_v2_dataset_keys == {"notes-dataset": b"n" * 32}
    assert app.local_first_sync_service.personal_context_service is None


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement_publication", [False, True])
async def test_network_failure_retires_only_its_own_runtime_publication(
    tmp_path, monkeypatch, replacement_publication
):
    profile, state, _link, backend, _custodian, coordinator, key = owners(tmp_path)
    app = runtime_app(profile, state, key)
    runtime = app.local_first_sync_service
    coordinator._local_first_sync = runtime
    bind_link_backend(monkeypatch, backend)

    class FailedServer:
        async def complete_personal_context_link(self, **_binding):
            if replacement_publication:
                with sqlite3.connect(state.db_path) as connection:
                    connection.execute(
                        "UPDATE personal_context_link_state SET state='complete'"
                    )
                reload_runtime(app)
            raise RuntimeError("network failure")

    coordinator._server = FailedServer()
    with sqlite3.connect(state.db_path) as connection:
        connection.execute(
            "UPDATE personal_context_link_state SET state='local_rebaseline_complete'"
        )
    link = state.get_personal_context_link_state(
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )
    with pytest.raises(RuntimeError, match="network failure"):
        await coordinator._complete(link)
    assert (runtime.personal_context_service is profile) is replacement_publication
    assert ("dataset-1" in runtime.dataset_keys) is replacement_publication
    assert runtime.dataset_keys["notes-dataset"] == b"n" * 32


@pytest.mark.parametrize("damage", [None, "missing", "legacy", "corrupt"])
def test_existing_only_recovery_reads_exact_owned_uncommitted_freeze(tmp_path, damage):
    from tldw_chatbook.Personal_Context.reconciliation import _snapshot_token

    profile, state, link, backend, custodian, coordinator, _key = owners(tmp_path)
    profile.acquire_first_link_freeze(
        plan_id=link["plan_id"],
        snapshot_token=_snapshot_token(*profile.first_link_snapshot()),
    )
    with sqlite3.connect(state.db_path) as connection:
        connection.execute("UPDATE personal_context_link_state SET state='applying'")
    link = state.get_personal_context_link_state(
        server_profile_id=SCOPE["server_profile_id"],
        authenticated_principal_id=SCOPE["authenticated_principal_id"],
    )
    canonical = profile._repo().db_path
    if damage == "missing":
        canonical.unlink()
    elif damage in {"legacy", "corrupt"}:
        with sqlite3.connect(canonical) as connection:
            if damage == "legacy":
                connection.execute("UPDATE personal_context_schema SET version=7")
            else:
                connection.execute("DROP TABLE first_link_freeze")
    operation = staged_link_recovery_operation(
        canonical, state, link, receipt_passphrase_provider=receipt_passphrase
    )
    if damage is None:
        with operation:
            assert custodian.load(**coordinator._key_binding(link))
        assert len(backend.calls) == 1
    else:
        with pytest.raises(ProfileLockedError), operation:
            custodian.load(**coordinator._key_binding(link))
        assert backend.calls == []
        if damage == "missing":
            assert not canonical.exists()


@pytest.mark.parametrize("entry", ["cleanup", "runtime"])
def test_completed_custody_rejects_contradicting_owned_commit_marker(
    tmp_path, monkeypatch, entry
):
    profile, state, link, backend, custodian, coordinator, key = owners(tmp_path)
    with sqlite3.connect(profile._repo().db_path) as connection:
        connection.execute(
            "INSERT INTO first_link_rebaseline_commit VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
            (
                link["plan_id"],
                link["profile_id"],
                link["integrity_key_id"],
                "other-key-record",
                link["purge_generation"],
                link["rebaseline_version"],
                "2026-09-27T00:00:00Z",
            ),
        )
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.link_key_custody.KeyringPersonalContextLinkKeyCustodian",
        lambda: custodian,
    )
    with pytest.raises((ProfileLockedError, ValueError)) as failure:
        if entry == "cleanup":
            coordinator._cleanup_complete(link)
        else:
            reload_runtime(runtime_app(profile, state, key))
    assert backend.calls == []
    assert isinstance(failure.value, ProfileLockedError)
