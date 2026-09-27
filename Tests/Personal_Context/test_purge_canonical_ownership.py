"""Canonical cache ownership must survive cooperating profile replacements."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace

import pytest

from Tests.Personal_Context.test_profile_reconciliation import _snapshot
from Tests.Personal_Context.test_purge_bootstrap import (
    commit_barrier,
)
from Tests.Personal_Context.test_purge_bootstrap import (
    installation as _installation_fixture,
)
from Tests.Personal_Context.test_purge_canonical_admission import (
    _fresh_values,
    _operations,
)
from Tests.Personal_Context.test_purge_canonical_admission import (
    canonical as _canonical_fixture,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.reconciliation import (
    _snapshot_token,
    build_reconciliation_plan,
)
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
from tldw_chatbook.Personal_Context.service import PersonalContextService

installation = _installation_fixture
canonical = _canonical_fixture


def _second(repository, protector):
    return PersonalContextRepository(repository.db_path, key_protector=protector)


def _reviewed_writes(repository):
    token = _snapshot_token(
        repository.get_manifest(),
        repository.list_scopes(),
        repository.list_records(),
        repository.list_proposals(),
        {},
    )
    repository.acquire_first_link_freeze(
        plan_id="disposable-review", snapshot_token=token
    )
    return repository.first_link_reconciliation_writes(plan_id="disposable-review")


def _replace_profile(repository, *, reuse_identity=False):
    manifest = repository.get_manifest()
    scope = repository.list_scopes()[0]
    repository.destroy_profile_content()
    if not reuse_identity:
        manifest, scope = _fresh_values(repository, manifest)
    repository.reinitialize_destroyed_profile(manifest, scope)
    return manifest


def _rebaseline(repository, *, reuse_identity=False):
    local = repository.get_manifest()
    scope = repository.list_scopes()[0]
    remote = _snapshot(
        scopes=(
            scope.model_copy(
                update={"profile_id": "profile-server", "scope_id": "scope-server"}
            ),
        ),
        records=(),
    )
    if reuse_identity:
        remote = replace(
            remote,
            manifest=remote.manifest.model_copy(
                update={"profile_id": local.profile_id}
            ),
            scopes=tuple(
                item.model_copy(update={"profile_id": local.profile_id})
                for item in remote.scopes
            ),
        )
    plan = build_reconciliation_plan(
        local_manifest=local,
        local_scopes=repository.list_scopes(),
        local_records=repository.list_records(),
        local_proposals=(),
        remote=remote,
        local_workspace_bindings={},
    )
    assert not plan.required_decision_ids
    repository.acquire_first_link_freeze(
        plan_id=plan.plan_id, snapshot_token=plan.local_snapshot_token
    )
    repository.apply_reviewed_link(
        plan=plan, remote=remote, decisions={}, integrity_key=b"s" * 32
    )
    repository.release_first_link_freeze(plan_id=plan.plan_id)
    return remote.manifest


@pytest.mark.parametrize("reuse_identity", [False, True])
@pytest.mark.parametrize(
    "operation",
    [
        "manifest",
        "records",
        "runtime",
        "bindings",
        "outbox",
        "quarantine",
        "heads",
        "destroyed",
        "key_version",
        "integrity_key",
        "write_runtime",
        "write_outbox",
        "quarantine_write",
        "local_remove",
        "release_freeze",
    ],
)
def test_cached_owner_rejects_another_instances_start_fresh(
    canonical, operation, reuse_identity
):
    stale, _, _, protector, record = canonical
    current = _second(stale, protector)
    _replace_profile(current, reuse_identity=reuse_identity)
    protector.calls.clear()
    with pytest.raises(ProfileLockedError):
        _operations(stale, record)[operation]()
    assert stale._keys is None
    assert protector.calls == []
    assert current.get_manifest() is not None


@pytest.mark.parametrize("reuse_identity", [False, True])
@pytest.mark.parametrize("operation", ["key_version", "write_runtime", "write_outbox"])
def test_cached_owner_rejects_another_instances_rebaseline(
    canonical, operation, reuse_identity
):
    stale, _, _, protector, record = canonical
    current = _second(stale, protector)
    _rebaseline(current, reuse_identity=reuse_identity)
    with pytest.raises(ProfileLockedError):
        _operations(stale, record)[operation]()
    assert stale._keys is None
    assert current.current_key_version() == 2


def test_cached_pre_profile_owner_attaches_only_to_authenticated_first_creation(
    installation,
):
    path, _, protector = installation
    first = PersonalContextRepository(path, key_protector=protector)
    current = PersonalContextRepository(path, key_protector=protector)
    manifest = PersonalContextService(current).create_profile()
    first.commit_runtime_policy("global", {"v": 1})
    assert first.get_manifest() == manifest


def test_cached_pre_profile_owner_cannot_adopt_replaced_key_epoch(installation):
    path, _, protector = installation
    stale = PersonalContextRepository(path, key_protector=protector)
    current = PersonalContextRepository(path, key_protector=protector)
    PersonalContextService(current).create_profile()
    _replace_profile(current, reuse_identity=True)
    with pytest.raises(ProfileLockedError):
        stale.commit_runtime_policy("global", {"v": 1})
    assert stale._keys is None


def test_metadata_generation_must_match_authenticated_manifest(canonical):
    repository, _, _, _, _ = canonical
    with closing(sqlite3.connect(repository.db_path)) as connection:
        connection.execute("UPDATE profile_meta SET purge_generation = 99")
        connection.commit()
    with pytest.raises(ProfileLockedError):
        repository.commit_runtime_policy("global", {"v": 1})
    assert repository._keys is None


def test_reopened_owner_rejects_metadata_manifest_generation_disagreement(canonical):
    repository, _, _, protector, _ = canonical
    with closing(sqlite3.connect(repository.db_path)) as connection:
        connection.execute("UPDATE profile_meta SET purge_generation = 99")
        connection.commit()
    reopened = _second(repository, protector)
    with pytest.raises(ProfileLockedError):
        reopened.commit_runtime_policy("global", {"v": 1})
    assert reopened._keys is None


def test_current_owner_and_reopen_continue_after_own_start_fresh(canonical):
    repository, _, _, protector, _ = canonical
    manifest = _replace_profile(repository)
    repository.commit_runtime_policy("global", {"v": 1})
    reopened = _second(repository, protector)
    assert reopened.get_manifest() == manifest
    assert reopened.get_runtime_policy("global") == {"v": 1}


def test_current_owner_and_reopen_continue_after_own_rebaseline(canonical):
    repository, _, _, protector, _ = canonical
    manifest = _rebaseline(repository)
    repository.commit_runtime_policy("global", {"v": 1})
    reopened = _second(repository, protector)
    assert reopened.get_manifest() == manifest
    assert reopened.get_runtime_policy("global") == {"v": 1}


def test_removed_owner_cannot_delete_replacement_keys(canonical):
    stale, _, _, protector, _ = canonical
    stale.destroy_profile_content()
    current = _second(stale, protector)
    service = PersonalContextService(current)
    service.start_fresh_profile()
    with pytest.raises(ProfileLockedError):
        stale.destroy_profile_content()
    assert current.get_manifest() is not None


def test_destination_transaction_rechecks_owner_after_begin(canonical, monkeypatch):
    repository, _, _, _, _ = canonical
    connect = repository._connect
    opened = 0

    def changed():
        nonlocal opened
        opened += 1
        if opened == 2:
            with closing(sqlite3.connect(repository.db_path)) as connection:
                connection.execute("UPDATE profile_meta SET purge_generation = 99")
                connection.commit()
        return connect()

    monkeypatch.setattr(repository, "_connect", changed)
    with pytest.raises(ProfileLockedError):
        repository.commit_runtime_policy("global", {"v": 1})
    with closing(sqlite3.connect(repository.db_path)) as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM local_runtime_policy").fetchone()[
                0
            ]
            == 0
        )


def test_failed_own_commit_does_not_publish_replacement_identity(
    canonical, monkeypatch
):
    repository, _, _, _, _ = canonical
    connect = repository._connect

    class FailCommit:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def commit(self):
            raise sqlite3.OperationalError("disposable commit fault")

    monkeypatch.setattr(repository, "_connect", lambda: FailCommit(connect()))
    with pytest.raises(sqlite3.OperationalError, match="disposable commit fault"):
        repository.destroy_profile_content()
    monkeypatch.setattr(repository, "_connect", connect)
    assert repository.get_manifest() is not None
    assert repository.current_key_version() == 1


def test_delayed_writer_rejects_replacement_before_admission(canonical, monkeypatch):
    stale, _, _, protector, record = canonical
    current = _second(stale, protector)
    entered, release = threading.Event(), threading.Event()
    main_thread = threading.get_ident()
    mutation = PersonalContextLifecycle.mutation

    @contextmanager
    def paused(self, owner):
        if threading.get_ident() != main_thread:
            entered.set()
            assert release.wait(15)
        with mutation(self, owner):
            yield

    monkeypatch.setattr(PersonalContextLifecycle, "mutation", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_operations(stale, record)["write_outbox"])
        try:
            assert entered.wait(2)
            _replace_profile(current)
        finally:
            release.set()
        with pytest.raises(ProfileLockedError):
            future.result(10)
    assert current.list_pending_outbox()


def test_same_generation_manifest_revision_does_not_stale_other_owner(canonical):
    repository, _, _, protector, _ = canonical
    cached = _second(repository, protector)
    manifest = repository.get_manifest()
    revision = manifest.model_copy(
        update={
            "revision": manifest.revision + 1,
            "current_version_id": "manifest-updated",
        }
    )
    repository.commit_manifest_version(
        revision, expected_version_id=manifest.current_version_id
    )
    cached.commit_runtime_policy("global", {"v": 1})
    assert repository.get_runtime_policy("global") == {"v": 1}


@pytest.mark.parametrize("reuse_identity", [False, True])
@pytest.mark.parametrize("operation", ["key_version", "integrity_key"])
def test_nested_key_read_rejects_same_holder_replacement(
    canonical, reuse_identity, operation
):
    stale, _, _, protector, record = canonical
    current = _second(stale, protector)
    held_keys = stale._keys
    call = (
        (lambda: stale.active_integrity_key_matches(held_keys.integrity_key))
        if operation == "integrity_key"
        else _operations(stale, record)[operation]
    )
    with _reviewed_writes(stale):
        _replace_profile(current, reuse_identity=reuse_identity)
        with pytest.raises(ProfileLockedError):
            call()
        assert stale._keys is None


@pytest.mark.parametrize("terminal", [False, True])
def test_nested_read_rechecks_same_holder_registry_fence(
    canonical, monkeypatch, terminal
):
    repository, _, registry, _, _ = canonical
    with _reviewed_writes(repository):
        commit_barrier(repository.db_path, registry, terminal=terminal)
        opened = []
        connect = repository._connect

        def tracked():
            opened.append(True)
            return connect()

        monkeypatch.setattr(repository, "_connect", tracked)
        with pytest.raises(ProfileLockedError, match="personal_context_purge_fenced"):
            repository.current_key_version()
        assert opened == []
