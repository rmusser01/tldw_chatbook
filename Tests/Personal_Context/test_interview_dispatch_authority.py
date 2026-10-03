"""Explicit interview selection stays separate from automatic context authority."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import FrozenInstanceError, replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tldw_profile_core import (
    AgentVisibility,
    InterviewAudience,
    ProfileRecord,
    SyncMode,
)

from Tests.Personal_Context.conftest import record_factory as _record_factory
from Tests.Personal_Context.test_interview_coordinator import _pack
from Tests.Personal_Context.test_interview_record_dispatch import coordinator
from Tests.Personal_Context.test_purge_canonical_admission import (
    canonical as _canonical,
)
from Tests.Personal_Context.test_purge_canonical_admission import (
    installation as _installation,
)
from Tests.Personal_Context.test_purge_interview_dispatch import answer, provider
from Tests.Personal_Context.test_purge_snapshot_identity import reference
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
)
from tldw_chatbook.Personal_Context.interview_provider import (
    InterviewProviderError,
    InterviewProviderRequest,
)
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextDispatchPolicy,
    PersonalContextDispatchRecord,
    PersonalContextDispatchReference,
    PersonalContextOwner,
)
from tldw_chatbook.Personal_Context.runtime_policy import GLOBAL_POLICY_ID
from tldw_chatbook.Personal_Context.service import ProfileConflictError, RecordMutation

canonical = _canonical
installation = _installation
record_factory = _record_factory
pytestmark = pytest.mark.bootstrap_profile


def selected(canonical, *, records=None, audience=InterviewAudience.PERSONAL):
    repository, service, _registry, _protector, record = canonical
    identity = reference(repository)
    records = (record,) if records is None else records
    return InterviewProviderRequest(
        pack=_pack(audience),
        scope_id=record.scope_id,
        question_attempt=1,
        existing_records=records,
        dispatch_reference=service.capture_interview_dispatch_reference(
            scope_id=record.scope_id,
            audience=audience,
            owner=identity.owner,
            generation=identity.generation,
            existing_records=records,
        ),
    )


def unit_reference(**kwargs):
    return PersonalContextDispatchReference(
        PersonalContextOwner("/private/tmp/chatbook34-unit.db", "profile-1"),
        1,
        **kwargs,
    )


@pytest.mark.parametrize(
    "scope",
    [
        [],
        (),
        ("s", "v"),
        ("s", "v", None, "extra"),
        ("", "v", None),
        ("s", 1, None),
        ("s", "v", ""),
        ("s", "v", object()),
    ],
)
def test_explicit_scope_rejects_mutable_partial_or_untyped_authority(scope):
    with pytest.raises((TypeError, ValueError)):
        unit_reference(records=(), interview_scope=scope)


@pytest.mark.parametrize(
    "records",
    [
        None,
        [],
        (object(),),
        (PersonalContextDispatchRecord("r", "v", "other"),),
        (PersonalContextDispatchRecord("r", "v", "s"),) * 2,
    ],
)
def test_explicit_scope_requires_exact_unique_scoped_records(records):
    with pytest.raises((TypeError, ValueError)):
        unit_reference(records=records, interview_scope=("s", "v", None))


def test_explicit_scope_cannot_be_combined_with_automatic_policy():
    with pytest.raises(ValueError):
        unit_reference(
            policy=PersonalContextDispatchPolicy(
                ((GLOBAL_POLICY_ID, "on"), ("s", None))
            ),
            records=(),
            interview_scope=("s", "v", None),
        )


@settings(max_examples=25)
@given(st.integers(min_value=257, max_value=400))
def test_explicit_record_count_is_not_the_automatic_serializer_cap(count):
    records = tuple(
        PersonalContextDispatchRecord(str(i), "v", "s") for i in range(count)
    )
    assert (
        unit_reference(records=records, interview_scope=("s", "v", None)).records
        == records
    )
    with pytest.raises(ValueError):
        unit_reference(
            policy=PersonalContextDispatchPolicy(
                ((GLOBAL_POLICY_ID, "on"), ("s", None))
            ),
            records=records,
        )


@given(st.text(min_size=513, max_size=520))
def test_explicit_scope_identity_is_bounded(value):
    with pytest.raises(ValueError):
        unit_reference(records=(), interview_scope=(value, "v", None))


def test_explicit_reference_is_hidden_frozen_and_preserves_owner():
    captured = unit_reference(
        records=(), interview_scope=("scope-canary", "v-canary", None)
    )
    assert "canary" not in repr(captured)
    with pytest.raises(FrozenInstanceError):
        captured.interview_scope = None
    assert unit_reference().records is None


@pytest.mark.parametrize(
    "change",
    [
        "owner-only",
        "automatic",
        "scope",
        "audience",
        "profile",
        "version",
        "mutable",
        "missing",
        "duplicate",
    ],
)
def test_configured_interview_refuses_incomplete_or_mismatched_source(
    canonical, change
):
    repository, service, _registry, _protector, record = canonical
    captured, calls = selected(canonical), []
    if change == "owner-only":
        captured = replace(captured, dispatch_reference=reference(repository))
    elif change == "automatic":
        service.set_runtime_enabled(True)
        automatic = ProfileContextService(service).build_snapshot(
            ProfileContextRequest(
                current_user_text="question", available_input_tokens=20000
            )
        )
        assert automatic.serialized_block
        captured = replace(captured, dispatch_reference=automatic.dispatch_reference)
    elif change == "scope":
        captured = replace(captured, scope_id="other-scope")
    elif change == "audience":
        captured = replace(captured, pack=_pack(InterviewAudience.WORKSPACE))
    else:
        records = {
            "profile": (record.model_copy(update={"profile_id": "other-profile"}),),
            "version": (record.model_copy(update={"version_id": "other-version"}),),
            "mutable": [record],
            "missing": (),
            "duplicate": (record, record),
        }[change]
        captured = replace(captured, existing_records=records)
    with pytest.raises(InterviewProviderError, match="personal_context_unavailable"):
        provider(repository, lambda **kw: calls.append(kw) or answer()).next_question(
            captured
        )
    assert calls == []


def test_authenticated_empty_interview_selection_still_contacts_provider(canonical):
    captured, calls = selected(canonical, records=()), []
    provider(canonical[0], lambda **kw: calls.append(kw) or answer()).next_question(
        captured
    )
    assert captured.dispatch_reference.records == ()
    assert (
        json.loads(calls[0]["messages_payload"][1]["content"])[
            "eligible_existing_records"
        ]
        == []
    )


def test_real_interview_retry_reselects_newly_private_record(canonical, monkeypatch):
    service, record = canonical[1], canonical[4]

    def change_first(request):
        if request.question_attempt == 1:
            service.update_record(
                record.record_id,
                RecordMutation(
                    controls=record.controls.model_copy(
                        update={"agent_visibility": AgentVisibility.USER_ONLY}
                    )
                ),
                expected_version_id=record.version_id,
            )

    target, calls, requests = coordinator(canonical, monkeypatch, change_first)
    first = target.start(kind="personal", scope_id=record.scope_id, mode="adaptive")
    assert calls == []
    assert first.provider_error == "personal_context_unavailable"
    retried = target.retry(first.session_id)
    assert requests[-1].existing_records == ()
    assert len(calls) == 1
    assert retried.question is not None


def test_same_captured_interview_retry_refuses_newly_private_record(canonical):
    repository, service, _registry, _protector, record = canonical
    captured, calls = selected(canonical), []

    def failing(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("disposable failure")

    target = provider(repository, failing)
    with pytest.raises(InterviewProviderError):
        target.next_question(captured)
    service.archive_record(record.record_id, expected_version_id=record.version_id)
    with pytest.raises(InterviewProviderError, match="personal_context_unavailable"):
        target.next_question(captured)
    assert len(calls) == 1


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_current_selected_interview_record_requires_authenticated_head(
    canonical, damage
):
    repository, _service, _registry, _protector, record = canonical
    captured, calls = selected(canonical), []
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        if damage == "missing":
            connection.execute(
                "DELETE FROM object_heads WHERE object_type = 'record' AND object_id = ?",
                (record.record_id,),
            )
        else:
            connection.execute(
                "UPDATE encrypted_objects SET ciphertext = ? WHERE object_type = 'record' AND object_id = ?",
                (b"corrupt", record.record_id),
            )
    with pytest.raises(InterviewProviderError, match="personal_context_unavailable"):
        provider(repository, lambda **kw: calls.append(kw) or answer()).next_question(
            captured
        )
    assert calls == []


def test_device_only_visible_record_remains_automatic_but_not_interview_eligible(
    canonical,
):
    repository, service, _registry, _protector, record = canonical
    private = service.create_manual_record(
        scope_id=record.scope_id,
        payload=record.payload.model_copy(update={"subject": "local.other"}),
        semantic_key=None,
        controls=record.controls.model_copy(update={"sync_mode": SyncMode.DEVICE_ONLY}),
    )
    captured, calls = selected(canonical, records=(private,)), []
    with pytest.raises(InterviewProviderError, match="personal_context_unavailable"):
        provider(repository, lambda **kw: calls.append(kw) or answer()).next_question(
            captured
        )
    assert calls == []
    service.set_runtime_enabled(True)
    automatic = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(
            current_user_text="question", available_input_tokens=20000
        )
    )
    assert private.record_id in {
        r.record_id for r in automatic.dispatch_reference.records
    }
    with repository.dispatch_sync(automatic.dispatch_reference):
        calls.append(True)
    assert calls == [True]


def test_capture_binding_version_change_during_target_validation_refuses(
    canonical, monkeypatch
):
    repository, service, _registry, _protector, _record = canonical
    scope = service.create_workspace_scope("original-workspace", "Original")
    identity, validate = reference(repository), service.validate_interview_target

    def remapped(**kwargs):
        value = validate(**kwargs)
        service.map_workspace_scope("replacement-workspace", scope.scope_id)
        return value

    monkeypatch.setattr(service, "validate_interview_target", remapped)
    with pytest.raises(ProfileConflictError):
        service.capture_interview_dispatch_reference(
            scope_id=scope.scope_id,
            audience=InterviewAudience.WORKSPACE,
            owner=identity.owner,
            generation=identity.generation,
            existing_records=(),
        )


def test_service_provider_authenticates_every_record_beyond_automatic_cap(canonical):
    repository, service, _registry, _protector, record = canonical
    records = tuple(
        ProfileRecord.model_validate(
            {
                **record.model_dump(mode="python"),
                "record_id": f"bulk-{i}",
                "semantic_key": None,
            }
        )
        for i in range(257)
    )
    manifest = service.get_manifest()
    repository.commit_interview_batch(
        records,
        service._next_manifest(manifest),
        expected_record_versions={item.record_id: None for item in records},
        expected_manifest_version=manifest.current_version_id,
    )
    source = (record, *records)
    captured, calls = selected(canonical, records=source), []
    expected = tuple(
        PersonalContextDispatchRecord(
            r.record_id, r.version_id, r.scope_id, r.expires_at
        )
        for r in source
    )
    assert captured.dispatch_reference.records == expected
    target = provider(repository, lambda **kw: calls.append(kw) or answer())
    target.next_question(captured)
    assert json.loads(calls[0]["messages_payload"][1]["content"])[
        "eligible_existing_records"
    ] == [r.model_dump(mode="json") for r in source]
    tail = source[-1]
    assert source.index(tail) > 256
    service.archive_record(tail.record_id, expected_version_id=tail.version_id)
    with pytest.raises(InterviewProviderError, match="personal_context_unavailable"):
        target.next_question(captured)
    assert len(calls) == 1
