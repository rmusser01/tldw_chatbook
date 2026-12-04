"""Actual app composition uses original control owners, not profile bootstrap."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace

import httpx
import keyring
import pytest
import pytest_asyncio

from Tests.Personal_Context import test_purge_owner_composition as owners
from Tests.Personal_Context import test_purge_service as coordinator
from Tests.Personal_Context.conftest import record_factory as _record_factory
from Tests.Personal_Context.test_purge_bootstrap import commit_barrier
from Tests.Personal_Context.test_purge_bootstrap import installation as _installation
from Tests.Personal_Context.test_purge_key_durability import SecureKeyring
from Tests.Sync_Interop import test_personal_context_committed_purge_ack as ack
from tldw_chatbook import app_feature_glue
from tldw_chatbook.app import TldwCli
from tldw_chatbook.Notifications import ClientNotificationsDB
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
from tldw_chatbook.runtime_policy.server_parity_state import SYNC_STATE_DB_FILENAME
from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

installation = _installation
composition = owners.composition
record_factory = _record_factory
observed_binding = ack.observed_binding
transport = ack.transport
original_service_getter = TldwCli.get_personal_context_service


@pytest.fixture
def canonical(installation, record_factory, request):
    if request.node.name == "test_factory_unsupported_native_custody_preserves_owners":
        from tldw_chatbook.Personal_Context.key_protector import (
            KeyringProfileKeyProtector,
        )

        installation = (*installation[:2], KeyringProfileKeyProtector())
    return owners.canonical.__wrapped__(installation, record_factory)


@pytest.fixture(autouse=True)
def unadmitted_check_case(observed_binding, request, monkeypatch):
    if request.node.name.startswith("test_factory_check_"):
        monkeypatch.setattr(
            owners, "_begin", lambda case: ack._link(case[2], case[5].binding)
        )


def _forbidden(*_args, **_kwargs):
    raise AssertionError("ordinary content, credential or network work forbidden")


@pytest.mark.parametrize("prior_storage", ["none", "sync", "canonical-v8", "both-v9"])
def test_startup_provisions_before_content_without_test_factory(
    tmp_path, monkeypatch, prior_storage
):
    from tldw_chatbook.Personal_Context.recovery import canonical_storage_catalogs

    path = tmp_path / "profile.db"
    sync_path = tmp_path / SYNC_STATE_DB_FILENAME
    scope = {
        "server_profile_id": "legacy-server",
        "authenticated_principal_id": "legacy-user",
        "workspace_scope": None,
    }
    if prior_storage in {"canonical-v8", "both-v9"}:
        source_version = 8 if prior_storage == "canonical-v8" else 9
        catalog = min(
            sql
            for version, sql in canonical_storage_catalogs()
            if version == source_version
            and not any("canonical_purge_fence" in row for row in sql)
        )
        with closing(sqlite3.connect(path)) as connection, connection:
            for ddl in sorted(catalog, key=lambda sql: not sql.startswith("CREATE TABLE")):
                connection.execute(ddl)
            connection.execute(
                "INSERT INTO personal_context_schema VALUES (1, ?)", (source_version,)
            )
        path.chmod(0o600)
    if prior_storage in {"sync", "both-v9"}:
        with monkeypatch.context() as patches:
            def record_v9(_repo, connection):
                with connection:
                    connection.execute("DELETE FROM schema_version")
                    connection.execute("INSERT INTO schema_version VALUES (9)")

            patches.setattr(SyncStateRepository, "_migrate_purge_control_schema", record_v9)
            SyncStateRepository(sync_path).set_sync_v2_profile_state(
                **scope, profile_mode="local_first_sync", device_id="legacy-device",
                dataset_id="legacy-dataset",
            )

    backend = SecureKeyring()
    monkeypatch.setattr(keyring, "get_keyring", lambda: backend)
    monkeypatch.setattr(app_feature_glue, "get_user_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.paths.get_personal_context_db_path", lambda: path
    )
    app = TldwCli.__new__(TldwCli)
    app.client_notifications_db = ClientNotificationsDB(":memory:")
    try:
        app._wire_server_parity_state_repositories()

        registry = app._personal_context_purge_registry
        assert registry is not None
        assert app.sync_state_repository is registry.state_repository
        assert registry.lifecycle.committed_records(commit_owner(path)) == ()
        if prior_storage in {"sync", "both-v9"}:
            assert registry.state_repository.get_sync_v2_profile_state(**scope)[
                "device_id"
            ] == "legacy-device"
        if prior_storage in {"none", "sync"}:
            assert not path.exists()
        assert PersonalContextRepository(path).create_provisional_profile()
    finally:
        app.server_parity_state.close()
        app.client_notifications_db.close()


@pytest.fixture
def startup_app(installation, monkeypatch):
    path, _registry, _keys = installation
    # Exercise the real app method without unrelated full-app construction.
    app = TldwCli.__new__(TldwCli)
    app.client_notifications_db = ClientNotificationsDB(":memory:")
    monkeypatch.setattr(app_feature_glue, "get_user_data_dir", lambda: path.parent)
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.paths.get_personal_context_db_path",
        lambda: path,
    )
    monkeypatch.setattr(TldwCli, "get_personal_context_service", _forbidden)
    monkeypatch.setattr(TldwCli, "_load_personal_context_sync_runtime", _forbidden)
    monkeypatch.setattr(PersonalContextRepository, "__init__", _forbidden)
    monkeypatch.setattr(InterviewDraftRepository, "__init__", _forbidden)
    yield app
    if hasattr(app, "server_parity_state"):
        app.server_parity_state.close()
    app.client_notifications_db.close()


@pytest.mark.parametrize("remove_custody", [False, True])
def test_startup_does_not_recreate_a_lost_terminal_registry(
    startup_app, installation, remove_custody
):
    path, registry, _keys = installation
    commit_barrier(path, registry, terminal=True)
    sync_path = registry.state_repository.db_path
    sync_path.rename(path.parent / "saved-sync.db")
    if remove_custody:
        (path.parent / "personal_context_purge_receipts").rename(
            path.parent / "saved-receipts"
        )

    startup_app._wire_server_parity_state_repositories()

    assert startup_app._personal_context_purge_registry is None
    assert not startup_app.sync_state_repository.is_durable
    assert not sync_path.exists()


@pytest.mark.parametrize("terminal", [False, True])
def test_startup_discovers_offline_committed_fence_before_content(
    startup_app, installation, terminal
):
    path, registry, keys = installation
    commit_barrier(path, registry, terminal=terminal)
    records_before = registry.lifecycle.committed_records(commit_owner(path))
    from tldw_chatbook.Personal_Context.purge_bootstrap import discover_purge_journal

    discovered = discover_purge_journal(registry, canonical_db_path=path)
    assert discovered.phase == ("acknowledged" if terminal else "received")

    startup_app._wire_server_parity_state_repositories()

    opened = startup_app._personal_context_purge_registry
    assert startup_app.sync_state_repository is opened.state_repository
    assert opened.lifecycle.state_repository is opened.state_repository
    assert opened.state_repository._require_purge_custody() is opened.receipt_protector
    status = startup_app._personal_context_purge_status
    assert status.state == ("acknowledged" if terminal else "retry_required")
    assert opened.lifecycle.committed_records(commit_owner(path)) == records_before
    assert keys.calls == []
    assert not path.exists()


def commit_owner(path):
    from Tests.Personal_Context.test_purge_journal import binding

    return binding(path).owner


@pytest.mark.parametrize("local", [False, True])
def test_discovery_refuses_authenticated_foreign_path_journals(
    installation, startup_app, local
):
    from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
    from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
    from tldw_chatbook.Personal_Context.purge_bootstrap import discover_purge_journal

    path, registry, keys = installation
    if local:
        commit_barrier(path, registry)
    foreign = journal(receipt(binding(path.with_name("foreign-profile.db"))))
    with registry.lifecycle.mutation(foreign.receipt.binding.owner):
        registry.state_repository.begin_personal_context_purge(
            foreign.receipt,
            sealed_journal=registry.receipt_protector.seal(foreign, create=True),
        )
    assert registry.lifecycle.committed_records(foreign.receipt.binding.owner)

    with pytest.raises(ProfileLockedError):
        discover_purge_journal(registry, canonical_db_path=path)

    startup_app._wire_server_parity_state_repositories()
    assert startup_app._personal_context_purge_registry is None
    assert startup_app._compose_personal_context_purge().state == "attention_required"
    assert keys.calls == []
    assert not path.exists()


def test_startup_corrupt_journal_preserves_control_and_refuses_factory(
    startup_app, installation, monkeypatch
):
    from tldw_chatbook.Personal_Context import purge_bootstrap
    from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError

    path, registry, keys = installation
    commit_barrier(path, registry)
    with closing(sqlite3.connect(registry.state_repository.db_path)) as connection:
        with connection:
            changed = connection.execute(
                "UPDATE personal_context_purge_journals SET sealed_journal=X'00'"
            ).rowcount
        assert changed == 1
    with pytest.raises(ProfileLockedError):
        purge_bootstrap.discover_purge_journal(registry, canonical_db_path=path)
    monkeypatch.setattr(purge_bootstrap, "build_purge_custodians", _forbidden)

    startup_app._wire_server_parity_state_repositories()
    result = startup_app._compose_personal_context_purge()

    assert startup_app._personal_context_purge_registry is None
    assert startup_app._personal_context_purge_sources is None
    assert result.state == "attention_required"
    with closing(sqlite3.connect(registry.state_repository.db_path)) as connection:
        assert connection.execute(
            "SELECT sealed_journal FROM personal_context_purge_journals"
        ).fetchone() == (b"\x00",)
    assert keys.calls == []
    assert not path.exists()


def test_startup_unavailable_registry_never_substitutes_ordinary_state(
    startup_app, installation, monkeypatch
):
    path, registry, keys = installation
    commit_barrier(path, registry)
    saved_directory = path.parent / "saved-receipts"
    (path.parent / "personal_context_purge_receipts").rename(saved_directory)

    startup_app._wire_server_parity_state_repositories()

    assert startup_app._personal_context_purge_registry is None
    status = startup_app._personal_context_purge_status
    assert status.state == "attention_required"
    assert status.reason == "personal_context_purge_proof_required"
    assert startup_app.sync_state_repository.is_durable
    assert keys.calls == []
    assert not path.exists()
    from tldw_chatbook.Personal_Context import purge_bootstrap

    monkeypatch.setattr(purge_bootstrap, "build_purge_custodians", _forbidden)
    result = startup_app._compose_personal_context_purge()
    assert result.state == "attention_required"
    assert startup_app._personal_context_purge_sources is None
    assert keys.calls == []


def test_app_memory_parity_fallback_clears_recovery_authority(
    startup_app, installation, monkeypatch
):
    from tldw_chatbook.Personal_Context import purge_bootstrap

    path, registry, keys = installation
    commit_barrier(path, registry)
    before = registry.lifecycle.committed_records(commit_owner(path))
    observed = []

    def unavailable(**options):
        state = options["sync_state_repository"]
        assert state.is_durable
        assert state._require_purge_custody()
        observed.append(state)
        raise OSError("disposable unrelated parity dependency unavailable")

    monkeypatch.setattr(
        app_feature_glue, "build_server_parity_state_repositories", unavailable
    )
    monkeypatch.setattr(purge_bootstrap, "build_purge_custodians", _forbidden)

    startup_app._wire_server_parity_state_repositories()
    result = startup_app._compose_personal_context_purge()

    assert len(observed) == 1
    assert not startup_app.sync_state_repository.is_durable
    assert startup_app._personal_context_purge_registry is None
    assert startup_app._personal_context_purge_sources is None
    assert result.state == "attention_required"
    assert registry.lifecycle.committed_records(commit_owner(path)) == before
    assert keys.calls == []
    assert not path.exists()


@pytest.mark.parametrize("cached", ["cold", "ready", "locked_retry"])
def test_foreign_startup_refusal_vetoes_ordinary_app_admission(
    canonical, monkeypatch, cached
):
    from Tests.Personal_Context.test_purge_journal import binding, journal, receipt
    from tldw_chatbook.Personal_Context import bootstrap
    from tldw_chatbook.Personal_Context.service import PersonalContextService

    repository, service, registry, keys, _record = canonical
    path = repository.db_path
    foreign = journal(receipt(binding(path.with_name("foreign-profile.db"))))
    with registry.lifecycle.mutation(foreign.receipt.binding.owner):
        registry.state_repository.begin_personal_context_purge(
            foreign.receipt,
            sealed_journal=registry.receipt_protector.seal(foreign, create=True),
        )
    assert registry.lifecycle.committed_records(commit_owner(path)) == ()
    app = TldwCli.__new__(TldwCli)
    app.client_notifications_db = ClientNotificationsDB(":memory:")
    monkeypatch.setattr(app_feature_glue, "get_user_data_dir", lambda: path.parent)
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.paths.get_personal_context_db_path",
        lambda: path,
    )
    saved = bootstrap.bootstrap_personal_context_service
    attempted = []

    def ordinary():
        attempted.append(True)
        return saved(db_path=path, key_protector=keys)

    monkeypatch.setattr(bootstrap, "bootstrap_personal_context_service", ordinary)
    if cached == "ready":
        app._personal_context_service = service
    elif cached == "locked_retry":
        app._personal_context_service = PersonalContextService.locked("before")
    keys.calls.clear()
    with closing(sqlite3.connect(path)) as connection:
        before = tuple(connection.iterdump())
    try:
        app._wire_server_parity_state_repositories()
        assert app._personal_context_purge_registry is None

        result = original_service_getter(app, retry_locked=cached == "locked_retry")

        assert result.status().locked
        assert app._personal_context_service is result
        assert attempted == []
        assert keys.calls == []
        with closing(sqlite3.connect(path)) as connection:
            assert tuple(connection.iterdump()) == before
    finally:
        app.server_parity_state.close()
        app.client_notifications_db.close()


def test_verified_no_journal_does_not_veto_original_ordinary_bootstrap(
    canonical, monkeypatch
):
    from tldw_chatbook.Personal_Context import bootstrap

    path = canonical[0].db_path
    app = TldwCli.__new__(TldwCli)
    app.client_notifications_db = ClientNotificationsDB(":memory:")
    monkeypatch.setattr(app_feature_glue, "get_user_data_dir", lambda: path.parent)
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.paths.get_personal_context_db_path",
        lambda: path,
    )
    saved = bootstrap.bootstrap_personal_context_service
    attempted = []

    def ordinary():
        result = saved(db_path=path, key_protector=canonical[3])
        attempted.append(result)
        return result

    monkeypatch.setattr(bootstrap, "bootstrap_personal_context_service", ordinary)
    try:
        app._wire_server_parity_state_repositories()
        assert app._personal_context_purge_status.state == "no_barrier"
        result = original_service_getter(app)
        assert attempted == [result]
        assert result.get_manifest() == canonical[1].get_manifest()
        assert original_service_getter(app) is result
        assert attempted == [result]
    finally:
        app.server_parity_state.close()
        app.client_notifications_db.close()


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("terminal", [False, True])
def test_complete_constructor_discovers_before_real_sync_and_captures_automatically(
    installation, monkeypatch, terminal
):
    from Tests.UI.personal_context_purge_startup_support import (
        configure_unmounted_startup,
        startup_database_owners,
    )
    from tldw_chatbook.Personal_Context import purge_bootstrap
    from tldw_chatbook.Personal_Context.key_protector import KeyringProfileKeyProtector
    from tldw_chatbook.runtime_policy.server_context import RuntimeServerContextProvider

    path, registry, keys = installation
    commit_barrier(path, registry, terminal=terminal)
    configure_unmounted_startup(monkeypatch, path.parent)
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.paths.get_personal_context_db_path",
        lambda: path,
    )
    events, forbidden = [], []
    discovered = []

    def denied(*_args, **_options):
        forbidden.append(True)
        raise AssertionError("ordinary Personal Context work during app startup")

    saved_load = KeyringProfileKeyProtector.load

    def receipt_only(protector, reference):
        if not reference.startswith("personal-context-purge-receipt-v1:"):
            denied()
        return saved_load(protector, reference)

    monkeypatch.setattr(KeyringProfileKeyProtector, "load", receipt_only)
    monkeypatch.setattr(KeyringProfileKeyProtector, "load_or_create", denied)
    monkeypatch.setattr(KeyringProfileKeyProtector, "replace", denied)
    for cls in (PersonalContextRepository, InterviewDraftRepository):
        monkeypatch.setattr(cls, "__init__", denied)
    monkeypatch.setattr(TldwCli, "get_personal_context_service", denied)
    monkeypatch.setattr(TldwCli, "_load_personal_context_sync_runtime", denied)
    monkeypatch.setattr(RuntimeServerContextProvider, "build_client", denied)
    monkeypatch.setattr(RuntimeServerContextProvider, "get_active_context", denied)
    monkeypatch.setattr(
        RuntimeServerContextProvider,
        "credential_store",
        property(denied, RuntimeServerContextProvider.credential_store.fset),
    )
    saved_discover = purge_bootstrap.discover_purge_journal

    def discover(owner, **options):
        value = saved_discover(owner, **options)
        assert value is not None
        discovered.append((owner, value))
        events.append("journal_discovered")
        return value

    monkeypatch.setattr(purge_bootstrap, "discover_purge_journal", discover)
    saved_wire = TldwCli._wire_server_parity_state_repositories

    def wired(app):
        saved_wire(app)
        assert app.sync_state_repository is discovered[0][0].state_repository
        events.append("parity_wired")

    monkeypatch.setattr(TldwCli, "_wire_server_parity_state_repositories", wired)
    for cls, event in (
        (ServerSyncService, "server_sync_constructed"),
        (LocalFirstSyncService, "local_first_sync_constructed"),
    ):
        saved = cls.__init__

        def initialized(service, *args, original=saved, marker=event, **options):
            original(service, *args, **options)
            assert service.state_repository is discovered[0][0].state_repository
            events.append(marker)

        monkeypatch.setattr(cls, "__init__", initialized)
    saved_capture = TldwCli._capture_personal_context_purge_sync_sources

    def captured(app):
        saved_capture(app)
        events.append("sync_sources_captured")

    monkeypatch.setattr(
        TldwCli, "_capture_personal_context_purge_sync_sources", captured
    )
    with startup_database_owners(monkeypatch, path.parent) as (owners_created, readers):
        app = TldwCli()
        assert events == [
            "journal_discovered",
            "parity_wired",
            "server_sync_constructed",
            "local_first_sync_constructed",
            "sync_sources_captured",
        ]
        assert app._personal_context_purge_status.state == (
            "acknowledged" if terminal else "retry_required"
        )
        state = discovered[0][0].state_repository
        assert state is not registry.state_repository
        assert state.is_durable
        assert app.server_parity_state.sync_state_repository is state
        assert app.sync_scope_service.state_repository is state
        assert app.server_sync_service.state_repository is state
        assert app.local_first_sync_service.state_repository is state
        assert app._personal_context_purge_sync_sources == (
            app.server_sync_service,
            app.local_first_sync_service,
            app.server_context_provider,
            app.runtime_policy,
        )
        assert app.local_first_sync_service.dataset_keys is app.sync_v2_dataset_keys
        assert app.sync_v2_dataset_keys == {}
        assert app.local_first_sync_service.personal_context_service is None
        assert forbidden == []
        assert keys.calls == []
        assert owners_created and readers
        assert not path.exists()
        if terminal:
            assert app._compose_personal_context_purge().state == "acknowledged"
            assert forbidden == []


@pytest_asyncio.fixture
async def factory_app(composition, transport, monkeypatch, request):
    case, original, _canonical, _drafts, custodian, runtime = composition
    path = original[0].db_path
    restarted = request.node.name.startswith("test_factory_reopened_owners")
    if restarted:
        if request.node.callspec.params["phase"] == "keys_removed":
            owners.cleanup(composition)
        else:
            completed = owners._complete(case)
            assert completed.inventory_complete and completed.phase == "received"
        with (
            closing(sqlite3.connect(case[2].state_repository.db_path)) as connection,
            connection,
        ):
            connection.execute("DELETE FROM personal_context_link_state")
        for protector in (original[3], case[1]):
            for operation in ("load", "load_or_create", "replace"):
                monkeypatch.setattr(protector, operation, _forbidden)
        for operation in (
            "load",
            "stage",
            "load_storage_key",
            "load_or_create_storage_key",
        ):
            monkeypatch.setattr(custodian, operation, _forbidden)
    app = TldwCli.__new__(TldwCli)
    app.client_notifications_db = ClientNotificationsDB(":memory:")
    monkeypatch.setattr(app_feature_glue, "get_user_data_dir", lambda: path.parent)
    monkeypatch.setattr(
        "tldw_chatbook.Personal_Context.paths.get_personal_context_db_path",
        lambda: path,
    )
    app._wire_server_parity_state_repositories()
    app.server_sync_service = ServerSyncService.from_server_context_provider(
        transport[3], state_repository=app.sync_state_repository
    )
    app.local_first_sync_service = LocalFirstSyncService(
        server_service=app.server_sync_service,
        state_repository=app.sync_state_repository,
        local_store=None,
        dataset_keys=(
            {"notes-dataset": b"n" * 32} if restarted else runtime.dataset_keys
        ),
        personal_context_service=None if restarted else original[1],
        personal_context_outbox_dispatcher=(
            None if restarted else runtime.personal_context_outbox_dispatcher
        ),
    )
    app.local_first_sync_service.personal_context_dataset_id = (
        None if restarted else case[5].binding.dataset_id
    )
    from tldw_chatbook.Personal_Context import purge_bootstrap

    production_builder = purge_bootstrap.build_purge_custodians
    monkeypatch.setattr(
        purge_bootstrap,
        "build_purge_custodians",
        lambda: (original[3], case[1], (custodian,)),
        raising=False,
    )
    monkeypatch.setattr(TldwCli, "get_personal_context_service", _forbidden)
    monkeypatch.setattr(TldwCli, "_load_personal_context_sync_runtime", _forbidden)
    monkeypatch.setattr(PersonalContextRepository, "__init__", _forbidden)
    monkeypatch.setattr(InterviewDraftRepository, "__init__", _forbidden)
    app._test_production_purge_custodian_builder = production_builder
    try:
        yield app
    finally:
        await transport[1].close()
        app.server_parity_state.close()
        app.client_notifications_db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["received", "keys_removed"])
async def test_factory_reopened_owners_recover_original_journal_before_ack(
    factory_app, composition, transport, phase
):
    assert owners._stored(composition[0]).phase == phase
    assert factory_app.local_first_sync_service.personal_context_service is None
    assert (
        factory_app.local_first_sync_service.personal_context_outbox_dispatcher is None
    )
    assert factory_app.local_first_sync_service.dataset_keys == {
        "notes-dataset": b"n" * 32
    }
    assert (
        factory_app.sync_state_repository.get_personal_context_link_state(
            server_profile_id=composition[0][5].binding.server_profile_id,
            authenticated_principal_id=composition[0][
                5
            ].binding.authenticated_principal_id,
        )
        is None
    )
    factory_app._capture_personal_context_purge_sync_sources()

    service = factory_app._compose_personal_context_purge()
    try:
        assert isinstance(
            service, coordinator.purge_service.PersonalContextPurgeService
        )
        assert service._binding == composition[0][5].binding
        assert service._state is factory_app.sync_state_repository
        assert service._canonical._repository._purge_recovery_only
        assert service._interviews._purge_recovery_only
        assert (await service.resume()).state == "acknowledged"
        assert owners._stored(composition[0]).phase == "acknowledged"
        assert [request.method for request in transport[2]] == ["POST"]
        import json

        sent = json.loads(transport[2][0].content)
        assert sent["dataset_id"] == composition[0][5].binding.dataset_id
        assert sent["device_id"] == composition[0][5].binding.device_id
        assert factory_app.local_first_sync_service.dataset_keys == {
            "notes-dataset": b"n" * 32
        }
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["server_sync_service", "local_first_sync_service"])
async def test_factory_unavailable_sync_source_returns_bounded_attention(
    factory_app, composition, transport, monkeypatch, source
):
    from tldw_chatbook.Personal_Context import purge_bootstrap

    factory_app._capture_personal_context_purge_sync_sources()
    monkeypatch.setattr(purge_bootstrap, "build_purge_custodians", _forbidden)
    delattr(factory_app, source)
    before = coordinator._content_snapshot(composition)

    result = factory_app._compose_personal_context_purge()

    assert result.state == "attention_required"
    assert coordinator._content_snapshot(composition) == before
    assert transport[2] == []


@pytest.mark.asyncio
async def test_factory_terminal_needs_no_sync_sources_content_custodians_or_peer(
    factory_app, composition, transport, monkeypatch
):
    try:
        assert (
            await coordinator._coordinator(composition, transport).resume()
        ).state == ("acknowledged")
        transport[2].clear()
        before = owners._stored(composition[0])
        from tldw_chatbook.Personal_Context import purge_bootstrap

        monkeypatch.setattr(purge_bootstrap, "build_purge_custodians", _forbidden)
        monkeypatch.setattr(transport[3], "get_active_context", _forbidden)
        monkeypatch.setattr(transport[3], "build_client", _forbidden)
        del factory_app.server_sync_service
        del factory_app.local_first_sync_service

        result = factory_app._compose_personal_context_purge()

        assert result.state == "acknowledged"
        assert result.generation == before.receipt.purge_generation
        assert owners._stored(composition[0]) == before
        assert transport[2] == []
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source", ["registry", "state", "server", "runtime", "provider", "runtime_context"]
)
async def test_factory_refuses_same_path_source_replacement(
    factory_app, composition, transport, monkeypatch, source
):
    factory_app._capture_personal_context_purge_sync_sources()
    from tldw_chatbook.Personal_Context import purge_bootstrap
    from tldw_chatbook.Personal_Context.purge_registry import open_purge_registry

    monkeypatch.setattr(purge_bootstrap, "build_purge_custodians", _forbidden)
    if source == "registry":
        path = composition[1][0].db_path
        factory_app._personal_context_purge_registry = open_purge_registry(
            data_dir=path.parent, canonical_db_path=path
        )
    elif source == "state":
        factory_app.sync_state_repository = SyncStateRepository(
            factory_app.sync_state_repository.db_path
        )
    elif source == "server":
        factory_app.server_sync_service = (
            ServerSyncService.from_server_context_provider(
                transport[3], state_repository=factory_app.sync_state_repository
            )
        )
    elif source == "runtime":
        factory_app.local_first_sync_service = LocalFirstSyncService(
            server_service=factory_app.server_sync_service,
            state_repository=factory_app.sync_state_repository,
            local_store=None,
        )
    else:
        from copy import copy

        server = factory_app.server_sync_service
        if source == "provider":
            server.client_provider = copy(server.client_provider)
        else:
            server.client_provider.runtime_context = copy(
                server.client_provider.runtime_context
            )
    before = coordinator._content_snapshot(composition)
    try:
        result = factory_app._compose_personal_context_purge()
        assert result.state == "attention_required"
        assert coordinator._content_snapshot(composition) == before
        assert transport[2] == []
    finally:
        await transport[1].close()


@pytest.mark.asyncio
async def test_factory_foreign_selection_cannot_hide_original_pending_binding(
    factory_app, composition, transport, monkeypatch
):
    factory_app._capture_personal_context_purge_sync_sources()
    provider = transport[3]
    original_state, revision = provider.runtime_context.snapshot()
    foreign = replace(original_state, active_server_id="foreign-server")
    monkeypatch.setattr(
        provider.runtime_context, "snapshot", lambda: (foreign, revision)
    )
    before = coordinator._content_snapshot(composition)
    try:
        result = factory_app._compose_personal_context_purge()
        assert result.state == "attention_required"
        assert coordinator._content_snapshot(composition) == before
        assert transport[2] == []
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revision", "app_registry"])
async def test_factory_rechecks_actual_sources_after_content_owner_composition(
    factory_app, composition, transport, monkeypatch, change
):
    factory_app._capture_personal_context_purge_sync_sources()
    from tldw_chatbook.Personal_Context import purge_bootstrap

    completed = []

    saved = purge_bootstrap.PersonalContextPurgeService.__init__

    def changed(service, **options):
        saved(service, **options)
        assert service._state is factory_app.sync_state_repository
        if change == "revision":
            transport[3].revision += 1
        else:
            factory_app._personal_context_purge_registry = None
        completed.append(change)

    monkeypatch.setattr(
        purge_bootstrap.PersonalContextPurgeService, "__init__", changed
    )
    before = coordinator._content_snapshot(composition)
    try:
        result = factory_app._compose_personal_context_purge()
        assert completed == [change]
        assert result.state == "attention_required"
        assert coordinator._content_snapshot(composition) == before
        assert transport[2] == []
    finally:
        await transport[1].close()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["registry", "server", "runtime"])
async def test_factory_rechecks_app_sources_after_final_peer_callback(
    factory_app, composition, transport, monkeypatch, source
):
    factory_app._capture_personal_context_purge_sync_sources()
    saved_constructor = coordinator.purge_service.PersonalContextPurgeService.__init__
    completed = []

    def composed(service, **options):
        saved_constructor(service, **options)
        completed.append("composed")

    monkeypatch.setattr(
        coordinator.purge_service.PersonalContextPurgeService, "__init__", composed
    )
    provider = transport[3]
    saved_context = provider.get_active_context

    def changed_context():
        context = saved_context()
        if completed == ["composed"]:
            attribute = {
                "registry": "_personal_context_purge_registry",
                "server": "server_sync_service",
                "runtime": "local_first_sync_service",
            }[source]
            setattr(factory_app, attribute, None)
            completed.append(source)
        return context

    monkeypatch.setattr(provider, "get_active_context", changed_context)
    before = coordinator._content_snapshot(composition)

    result = factory_app._compose_personal_context_purge()

    assert completed == ["composed", source]
    assert result.state == "attention_required"
    assert coordinator._content_snapshot(composition) == before
    assert transport[2] == []


@pytest.mark.asyncio
async def test_factory_check_compares_final_live_context_peer_with_original_capture(
    factory_app, composition, transport, monkeypatch
):
    factory_app._capture_personal_context_purge_sync_sources()
    server = factory_app.server_sync_service
    saved = server._capture_purge_context
    completed = []

    def changed(binding):
        if completed:
            transport[3].revision += 1
        result = saved(binding)
        completed.append(result)
        return result

    monkeypatch.setattr(server, "_capture_purge_context", changed)
    before = coordinator._content_snapshot(composition)

    result = factory_app._compose_personal_context_purge()

    assert len(completed) == 2
    assert completed[0][2] != completed[1][2]
    assert result.state == "attention_required"
    assert coordinator._content_snapshot(composition) == before
    assert transport[2] == []


@pytest.mark.asyncio
async def test_factory_check_derives_binding_from_live_link_and_sealed_history(
    factory_app, composition, transport
):
    assert composition[0][2].lifecycle.committed_records(composition[0][3]) == ()
    factory_app._capture_personal_context_purge_sync_sources()
    barrier = coordinator._barrier(composition)

    def response(request):
        if request.url.path.endswith("/pull"):
            return httpx.Response(
                200, json=coordinator._page(composition, envelopes=(barrier,))
            )
        assert owners._stored(composition[0]).phase == "keys_removed"
        return httpx.Response(200, json=ack._ack_response(request))

    transport[3].reply = response
    service = factory_app._compose_personal_context_purge()
    assert isinstance(service, coordinator.purge_service.PersonalContextPurgeService)
    assert service._binding == composition[0][5].binding
    assert (await service.check_server_deletion()).state == "acknowledged"
    assert [request.method for request in transport[2]] == ["GET", "POST"]


@pytest.mark.asyncio
async def test_factory_check_refuses_live_link_without_matching_sealed_generation(
    factory_app, composition, transport
):
    registry, binding = composition[0][2], composition[0][5].binding
    assert registry.lifecycle.committed_records(binding.owner) == ()
    changed = replace(binding, linked_generation=binding.linked_generation + 1)
    ack._link(registry, changed)
    assert (
        registry.state_repository.get_personal_context_link_state(
            server_profile_id=binding.server_profile_id,
            authenticated_principal_id=binding.authenticated_principal_id,
        )["purge_generation"]
        == changed.linked_generation
    )
    factory_app._capture_personal_context_purge_sync_sources()
    before = coordinator._content_snapshot(composition)

    result = factory_app._compose_personal_context_purge()

    assert result.state == "attention_required"
    assert coordinator._content_snapshot(composition) == before
    assert transport[2] == []


@pytest.mark.asyncio
async def test_factory_check_removed_integrity_without_journal_withholds_network(
    factory_app, composition, transport, monkeypatch
):
    from dataclasses import asdict

    from tldw_chatbook.Personal_Context.link_service import PersonalContextLinkService

    binding = composition[0][5].binding
    assert composition[0][2].lifecycle.committed_records(binding.owner) == ()
    composition[4].delete(**PersonalContextLinkService._key_binding(asdict(binding)))
    assert not composition[4]._staged
    saved_load = composition[4].load
    refused = []

    def missing(**fields):
        try:
            return saved_load(**fields)
        except ValueError:
            refused.append(fields)
            raise

    monkeypatch.setattr(composition[4], "load", missing)
    factory_app._capture_personal_context_purge_sync_sources()
    before = coordinator._content_snapshot(composition)
    service = factory_app._compose_personal_context_purge()

    assert isinstance(service, coordinator.purge_service.PersonalContextPurgeService)
    result = await service.check_server_deletion()

    assert refused == [PersonalContextLinkService._key_binding(asdict(binding))]
    assert result.state == "attention_required"
    assert coordinator._content_snapshot(composition) == before
    assert transport[2] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign", [False, True])
async def test_factory_check_authenticates_corrupt_history_before_filtering(
    factory_app, composition, transport, monkeypatch, foreign
):
    from Tests.Personal_Context.test_purge_inventory import _history
    from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalError
    from tldw_chatbook.Personal_Context.purge_models import purge_binding_digest

    case = composition[0]
    target = (
        replace(case[5].binding, server_profile_id="unselected-server")
        if foreign
        else case[5].binding
    )
    if foreign:
        _history(case, target)
    with closing(sqlite3.connect(case[2].state_repository.db_path)) as connection:
        with connection:
            guard = connection.execute(
                "SELECT sql FROM sqlite_master WHERE name='link_custody_guard_update'"
            ).fetchone()[0]
            connection.execute("DROP TRIGGER link_custody_guard_update")
            changed = connection.execute(
                "UPDATE personal_context_link_custody SET sealed_custody=X'00' "
                "WHERE binding_id=? AND owner_kind='link_integrity'",
                (purge_binding_digest(target),),
            ).rowcount
            connection.execute(guard)
        assert changed == 1
    factory_app._capture_personal_context_purge_sync_sources()
    saved = (
        factory_app._personal_context_purge_registry.receipt_protector.open_link_custody
    )
    refused = []

    def authenticate(sealed, *, binding):
        try:
            return saved(sealed, binding=binding)
        except PurgeJournalError:
            refused.append(binding)
            raise

    monkeypatch.setattr(
        factory_app._personal_context_purge_registry.receipt_protector,
        "open_link_custody",
        authenticate,
    )
    before = coordinator._content_snapshot(composition)

    result = factory_app._compose_personal_context_purge()

    assert refused == [target]
    assert result.state == "attention_required"
    assert coordinator._content_snapshot(composition) == before
    assert transport[2] == []


@pytest.mark.asyncio
async def test_factory_unsupported_native_custody_preserves_owners(
    factory_app, composition, transport, monkeypatch
):
    from tldw_chatbook.Personal_Context import purge_bootstrap
    from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError

    factory_app._capture_personal_context_purge_sync_sources()
    monkeypatch.setattr(
        purge_bootstrap,
        "build_purge_custodians",
        factory_app._test_production_purge_custodian_builder,
    )
    recorded = composition[1][0]._key_custody
    assert recorded[1].startswith("profile-key-keyring-v1:")
    backend = composition[1][3]._keyring
    values = dict(backend.values)
    saved = PersonalContextRepository._read_key_custody
    refused = []

    def preflight(repository, connection):
        try:
            return saved(repository, connection)
        except ProfileLockedError as error:
            assert str(error) == "canonical_key_custody_unproven"
            refused.append(repository)
            raise

    monkeypatch.setattr(PersonalContextRepository, "_read_key_custody", preflight)
    before = coordinator._content_snapshot(composition)
    service = factory_app._compose_personal_context_purge()
    assert isinstance(service, coordinator.purge_service.PersonalContextPurgeService)

    result = await service.resume()

    assert refused and all(owner._purge_recovery_only for owner in refused)
    assert result.state == "attention_required"
    assert owners._stored(composition[0]).phase == "received"
    assert coordinator._content_snapshot(composition) == before
    assert backend.values == values
    assert transport[2] == []
