"""Automatic policy fences use exact captured revisions, never current owners."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import FrozenInstanceError, replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from Tests.Agents.test_personal_context_purge_dispatch import (
    canonical as _canonical,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    installation as _installation,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    record_factory as _record_factory,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    snapshot as _snapshot,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextDispatchPolicy,
    PersonalContextDispatchReference,
)
from tldw_chatbook.Personal_Context.runtime_policy import GLOBAL_POLICY_ID

canonical = _canonical
installation = _installation
record_factory = _record_factory
snapshot = _snapshot
pytestmark = pytest.mark.bootstrap_profile


def test_actual_snapshot_captures_original_selected_policy_revisions(
    canonical, snapshot
):
    repository, service, _registry, _protector, _record = canonical
    scope = service.list_scopes()[0]
    policy = snapshot.dispatch_reference.policy

    assert policy.revisions == (
        (GLOBAL_POLICY_ID, repository.get_runtime_policy_version(GLOBAL_POLICY_ID)),
        (scope.scope_id, None),
    )
    assert policy.workspace_binding is None
    with pytest.raises(FrozenInstanceError):
        policy.revisions = ()


@pytest.mark.parametrize(
    "revisions",
    [
        (),
        ((GLOBAL_POLICY_ID, "g"),),
        ((GLOBAL_POLICY_ID, None), ("scope", None)),
        (("other", "g"), ("scope", None)),
        ((GLOBAL_POLICY_ID, "g"), (GLOBAL_POLICY_ID, None)),
        ((GLOBAL_POLICY_ID, "g"), ("scope", "")),
        [(GLOBAL_POLICY_ID, "g"), ("scope", None)],
        ((GLOBAL_POLICY_ID, "g"), ["scope", None]),
    ],
)
def test_policy_rejects_invalid_or_mutable_revisions(revisions):
    with pytest.raises((TypeError, ValueError)):
        PersonalContextDispatchPolicy(revisions)


@given(st.text(min_size=513, max_size=520))
def test_policy_versions_are_bounded(version):
    with pytest.raises(ValueError):
        PersonalContextDispatchPolicy(((GLOBAL_POLICY_ID, version), ("scope", None)))


@pytest.mark.parametrize("binding", [("foreign", "v"), ("scope", ""), ["scope", "v"]])
def test_policy_rejects_unselected_or_mutable_binding(binding):
    with pytest.raises((TypeError, ValueError)):
        PersonalContextDispatchPolicy(
            ((GLOBAL_POLICY_ID, "g"), ("global", None), ("scope", None)), binding
        )


def test_workspace_policy_requires_a_captured_binding():
    with pytest.raises(ValueError, match="binding_missing"):
        PersonalContextDispatchPolicy(
            ((GLOBAL_POLICY_ID, "g"), ("global", None), ("workspace", None))
        )


def test_reference_rejects_untyped_policy(snapshot):
    with pytest.raises(TypeError):
        replace(snapshot.dispatch_reference, policy={"revisions": []})


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_current_policy_dispatch_closes_sql_before_body(
    canonical, snapshot, monkeypatch, async_mode
):
    repository = canonical[0]
    saved, connections, verified = repository._connect, [], []
    saved_identity = repository._assert_dispatch_identity

    def observed(*args, **kwargs):
        connection = saved(*args, **kwargs)
        connections.append(connection)
        return connection

    def verify():
        assert connections
        for connection in connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")

    def verify_on_owner(reference):
        saved_identity(reference)
        verify()
        verified.append(True)

    monkeypatch.setattr(repository, "_connect", observed)
    monkeypatch.setattr(repository, "_assert_dispatch_identity", verify_on_owner)
    if async_mode:
        async with repository.dispatch(snapshot.dispatch_reference):
            assert verified == [True]
    else:
        with repository.dispatch_sync(snapshot.dispatch_reference):
            assert verified == [True]


def test_explicit_owner_only_dispatch_remains_available_when_automatic_disabled(
    canonical, snapshot
):
    repository, service, _registry, _protector, _record = canonical
    captured = snapshot.dispatch_reference
    explicit = PersonalContextDispatchReference(captured.owner, captured.generation)
    service.set_runtime_enabled(False)

    with repository.dispatch_sync(explicit):
        pass
    with pytest.raises(ProfileLockedError), repository.dispatch_sync(captured):
        pytest.fail("disabled automatic snapshot entered provider body")


@pytest.mark.parametrize(
    "inconsistency", ["absent-pointer", "head", "missing-envelope"]
)
def test_exact_current_policy_metadata_must_remain_consistent(
    canonical, snapshot, inconsistency
):
    repository = canonical[0]
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        if inconsistency == "absent-pointer":
            connection.execute(
                "DELETE FROM local_runtime_policy WHERE scope_id = ?",
                (GLOBAL_POLICY_ID,),
            )
        elif inconsistency == "head":
            connection.execute(
                "UPDATE object_heads SET version_id = ? "
                "WHERE object_type = 'runtime_policy' AND object_id = ?",
                ("unknown", GLOBAL_POLICY_ID),
            )
        else:
            connection.execute(
                "DELETE FROM encrypted_objects WHERE object_type = 'runtime_policy' "
                "AND object_id = ?",
                (GLOBAL_POLICY_ID,),
            )

    with (
        pytest.raises(ProfileLockedError),
        repository.dispatch_sync(snapshot.dispatch_reference),
    ):
        pytest.fail("inconsistent policy metadata entered provider body")


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_selected_scope_authority_requires_current_authenticated_scope(
    canonical, snapshot, damage
):
    repository, service, _registry, _protector, _record = canonical
    scope_id = service.list_scopes()[0].scope_id
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        if damage == "missing":
            connection.execute(
                "DELETE FROM object_heads WHERE object_type = 'scope' AND object_id = ?",
                (scope_id,),
            )
        else:
            connection.execute(
                "UPDATE encrypted_objects SET ciphertext = ? "
                "WHERE object_type = 'scope' AND object_id = ?",
                (b"corrupt", scope_id),
            )

    with (
        pytest.raises(ProfileLockedError),
        repository.dispatch_sync(snapshot.dispatch_reference),
    ):
        pytest.fail("missing or unverifiable scope retained automatic authority")
