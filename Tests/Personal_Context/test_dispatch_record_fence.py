"""Selected record authority is authenticated before SQL-free dispatch."""

from __future__ import annotations

import sqlite3
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from Tests.Agents.test_personal_context_dispatch_records import expiring_snapshot
from Tests.Agents.test_personal_context_purge_dispatch import canonical as _canonical
from Tests.Agents.test_personal_context_purge_dispatch import (
    installation as _installation,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    record_factory as _record_factory,
)
from Tests.Agents.test_personal_context_purge_dispatch import snapshot as _snapshot
from Tests.Personal_Context.test_context_service import (
    NOW,
    _record,
    _view,
    _ViewService,
)
from tldw_chatbook.Personal_Context import repository as repository_module
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextDispatchPolicy,
    PersonalContextDispatchRecord,
    PersonalContextDispatchReference,
    PersonalContextOwner,
)
from tldw_chatbook.Personal_Context.runtime_policy import GLOBAL_POLICY_ID

canonical = _canonical
installation = _installation
record_factory = _record_factory
snapshot = _snapshot
pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_expiry_after_native_identity_verification_refuses_body(
    canonical, monkeypatch, async_mode
):
    repository = canonical[0]
    captured, now, expires = expiring_snapshot(canonical)
    tick = {"now": now}
    connections, verified, calls = [], [], []
    saved_connect = repository._connect
    saved_identity = repository._assert_dispatch_identity

    class DispatchTime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = tick["now"]
            return value if tz is None else value.astimezone(tz)

    def observed_connect(*args, **kwargs):
        connection = saved_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    def verified_on_creator(reference):
        saved_identity(reference)
        assert connections
        for connection in connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")
        verified.append(True)
        tick["now"] = expires

    monkeypatch.setattr(repository_module, "datetime", DispatchTime)
    monkeypatch.setattr(repository, "_connect", observed_connect)
    monkeypatch.setattr(repository, "_assert_dispatch_identity", verified_on_creator)
    with pytest.raises(ProfileLockedError):
        if async_mode:
            async with repository.dispatch(captured.dispatch_reference):
                calls.append(True)
        else:
            with repository.dispatch_sync(captured.dispatch_reference):
                calls.append(True)
    assert verified == [True]
    assert calls == []


def reference(records=()):
    return PersonalContextDispatchReference(
        PersonalContextOwner("/private/tmp/chatbook33-unit.db", "profile-1"),
        1,
        PersonalContextDispatchPolicy(
            ((GLOBAL_POLICY_ID, "enabled-v1"), ("scope-global", None))
        ),
        records,
    )


@pytest.mark.parametrize(
    "records",
    [
        [],
        (object(),),
        (PersonalContextDispatchRecord("r", "v", "foreign-scope"),),
        (PersonalContextDispatchRecord("r", "v", "scope-global"),) * 2,
        tuple(
            PersonalContextDispatchRecord(str(i), "v", "scope-global")
            for i in range(257)
        ),
    ],
)
def test_record_reference_rejects_mutable_untyped_foreign_duplicate_or_oversize(
    records,
):
    with pytest.raises((TypeError, ValueError)):
        reference(records)


@pytest.mark.parametrize(
    "expires",
    [
        "tomorrow",
        NOW.replace(tzinfo=None),
        NOW.astimezone(timezone(timedelta(hours=1))),
        NOW.replace(microsecond=1),
    ],
)
def test_record_reference_rejects_noncanonical_expiry(expires):
    with pytest.raises(ValueError):
        PersonalContextDispatchRecord("r", "v", "scope-global", expires)


@given(st.text(min_size=513, max_size=520))
def test_record_identity_is_bounded(identity):
    with pytest.raises(ValueError):
        PersonalContextDispatchRecord(identity, "v", "scope-global")


def test_record_reference_is_frozen_content_free_and_requires_selected_policy():
    record = PersonalContextDispatchRecord(
        "record-canary", "version-canary", "scope-global", NOW
    )
    selected = reference((record,))
    assert "canary" not in repr(record)
    assert "canary" not in repr(selected)
    with pytest.raises(FrozenInstanceError):
        record.expires_at = None
    with pytest.raises(ValueError):
        replace(selected, policy=None)


@settings(max_examples=30)
@given(st.integers(min_value=0, max_value=5000))
def test_selected_record_references_match_only_whole_records_that_fit(input_tokens):
    records = tuple(
        _record(
            record_id=f"record-{i}", subject=f"subject-{i}", value=f"value-{i}" * 60
        ).model_copy(update={"version_id": "shared-version"})
        for i in range(8)
    )
    view = replace(_view(records), dispatch_reference=reference())
    captured = ProfileContextService(
        _ViewService(view), clock=lambda: NOW
    ).build_snapshot(
        ProfileContextRequest(
            current_user_text="question", available_input_tokens=input_tokens
        )
    )
    if not captured.serialized_block:
        assert captured.dispatch_reference.records == ()
        assert captured.source_version_ids == ()
        return
    selected = captured.dispatch_reference.records
    expected = tuple(
        record
        for record in records
        if record.payload.value in captured.serialized_block
    )
    assert tuple(item.record_id for item in selected) == tuple(
        item.record_id for item in expected
    )
    assert captured.source_version_ids == tuple(item.version_id for item in selected)


def test_unsupported_indicator_has_authenticated_empty_selection():
    source = _ViewService(
        replace(_view((), unsupported=True), dispatch_reference=reference())
    )
    captured = ProfileContextService(source, clock=lambda: NOW).build_snapshot(
        ProfileContextRequest(
            current_user_text="question", available_input_tokens=20000
        )
    )
    assert captured.serialized_block
    assert captured.dispatch_reference.records == ()


def test_clock_failure_refuses_selected_expiring_dispatch(canonical, monkeypatch):
    repository = canonical[0]
    captured, _now, _expires = expiring_snapshot(canonical)

    class UnavailableTime(datetime):
        @classmethod
        def now(cls, tz=None):
            raise OSError("private-clock-detail")

    monkeypatch.setattr(repository_module, "datetime", UnavailableTime)
    with (
        pytest.raises(
            ProfileLockedError, match="canonical_dispatch_clock_unavailable"
        ) as error,
        repository.dispatch_sync(captured.dispatch_reference),
    ):
        pytest.fail("unavailable clock admitted expiry-bound context")
    assert "private-clock-detail" not in str(error.value)
