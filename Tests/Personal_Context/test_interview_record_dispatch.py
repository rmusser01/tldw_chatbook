"""Real adaptive interview requests retain selected record eligibility."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import timedelta

import pytest
from tldw_profile_core import (
    AgentVisibility,
    InterviewAudience,
    ProfileRecord,
    ProfileScope,
    SyncMode,
    WorkingContextPayload,
)

from Tests.Agents.test_personal_context_dispatch_records import pin_dispatch_clock
from Tests.Personal_Context.conftest import record_factory as _record_factory
from Tests.Personal_Context.test_interview_coordinator import _pack
from Tests.Personal_Context.test_purge_canonical_admission import (
    canonical as _canonical,
)
from Tests.Personal_Context.test_purge_canonical_admission import (
    installation as _installation,
)
from Tests.Personal_Context.test_purge_interview_dispatch import provider
from Tests.Personal_Context.test_purge_snapshot_identity import reference
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
)
from tldw_chatbook.Personal_Context.interview_coordinator import (
    ProfileInterviewCoordinator,
)
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.interview_provider import FixedQuestionProvider
from tldw_chatbook.Personal_Context.service import RecordMutation

canonical = _canonical
installation = _installation
record_factory = _record_factory
pytestmark = pytest.mark.bootstrap_profile


def coordinator(
    canonical,
    monkeypatch,
    on_request=None,
    *,
    audience=InterviewAudience.PERSONAL,
    clock=None,
):
    repository, service, registry, _protector, _record = canonical
    identity = reference(repository)
    calls, requests = [], []
    pack = _pack(audience)

    def current_identity():
        manifest = service.get_manifest()
        return manifest.profile_id, manifest.purge_generation

    drafts = InterviewDraftRepository.memory_only(
        owner=identity.owner,
        generation=identity.generation,
        lifecycle=registry.lifecycle,
        identity_provider=current_identity,
    )
    target = provider(
        repository,
        lambda **kwargs: (
            calls.append(kwargs)
            or {
                "question_id": "q-1",
                "topic": pack.coverage_topics[0],
                "text": "What should I know?",
            }
        ),
    )
    saved = target.next_question

    def captured(request):
        if on_request is not None:
            on_request(request)
        requests.append(request)
        return saved(request)

    monkeypatch.setattr(target, "next_question", captured)
    options = {"clock": clock} if clock is not None else {}
    result = ProfileInterviewCoordinator(
        service=service,
        drafts=drafts,
        fixed_provider=FixedQuestionProvider(pack),
        adaptive_provider=target,
        **options,
    )
    return result, calls, requests


@pytest.mark.parametrize(
    "change", ["private", "device-only", "archive", "delete", "head-only"]
)
def test_real_interview_refuses_record_changed_after_capture(
    canonical, monkeypatch, change
):
    repository, service, _registry, _protector, record = canonical
    changed = []

    def change_record(request):
        assert request.existing_records == (record,)
        if change == "archive":
            service.archive_record(
                record.record_id, expected_version_id=record.version_id
            )
        elif change == "delete":
            service.delete_record(
                record.record_id, expected_version_id=record.version_id
            )
        elif change == "head-only":
            manifest_version = repository.get_manifest().current_version_id
            private = ProfileRecord.model_validate(
                {
                    **record.model_dump(mode="python"),
                    "version_id": "head-private-version",
                    "parent_version_id": record.version_id,
                    "updated_at": service.clock(),
                    "controls": record.controls.model_copy(
                        update={"agent_visibility": AgentVisibility.USER_ONLY}
                    ),
                }
            )
            repository.commit_record_version(
                private, expected_version_id=record.version_id
            )
            assert repository.get_manifest().current_version_id == manifest_version
        else:
            update = (
                {"agent_visibility": AgentVisibility.USER_ONLY}
                if change == "private"
                else {"sync_mode": SyncMode.DEVICE_ONLY}
            )
            service.update_record(
                record.record_id,
                RecordMutation(controls=record.controls.model_copy(update=update)),
                expected_version_id=record.version_id,
            )
        changed.append(True)

    target, calls, requests = coordinator(canonical, monkeypatch, change_record)
    session = target.start(kind="personal", scope_id=record.scope_id, mode="adaptive")
    assert len(requests) == 1
    assert changed == [True]
    assert calls == [], session


def test_real_interview_unchanged_records_permit_without_automatic_enablement(
    canonical, monkeypatch
):
    service, record = canonical[1], canonical[4]
    automatic = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(
            current_user_text="question", available_input_tokens=20000
        )
    )
    assert automatic.serialized_block == ""
    target, calls, requests = coordinator(canonical, monkeypatch)
    session = target.start(kind="personal", scope_id=record.scope_id, mode="adaptive")
    assert len(calls) == 1, session
    assert requests[0].existing_records == (record,)
    assert session.question is not None


@pytest.mark.parametrize("has_records", [False, True])
def test_current_workspace_interview_permits_exact_selection_with_automatic_disabled(
    canonical, monkeypatch, has_records
):
    repository, service, _registry, _protector, record = canonical
    scope = service.create_workspace_scope("workspace-current", "Current")
    source = ()
    if has_records:
        scoped = ProfileRecord.model_validate(
            {
                **record.model_dump(mode="python"),
                "record_id": "workspace-current-record",
                "scope_id": scope.scope_id,
            }
        )
        repository.commit_record_version(scoped, expected_version_id=None)
        source = (scoped,)
    assert not service.status().runtime_enabled
    target, calls, requests = coordinator(
        canonical, monkeypatch, audience=InterviewAudience.WORKSPACE
    )
    session = target.start(kind="workspace", scope_id=scope.scope_id, mode="adaptive")
    assert session.question is not None
    assert requests[0].existing_records == source
    assert json.loads(calls[0]["messages_payload"][1]["content"])[
        "eligible_existing_records"
    ] == [r.model_dump(mode="json") for r in source]


@pytest.mark.parametrize("kind", ["personal", "workspace"])
def test_scope_revision_alone_refuses_original_empty_interview_request(
    canonical, monkeypatch, kind
):
    repository, service, _registry, _protector, record = canonical
    if kind == "personal":
        service.archive_record(record.record_id, expected_version_id=record.version_id)
        scope = repository.get_scope(record.scope_id)
    else:
        scope = service.create_workspace_scope("scope-version-workspace", "Version")
    binding = repository.get_scope_binding_version(scope.scope_id)

    def revise(request):
        assert request.existing_records == ()
        revised = ProfileScope.model_validate(
            {
                **scope.model_dump(mode="python"),
                "version_id": "scope-revised-version",
                "updated_at": service.clock(),
            }
        )
        repository.commit_scope(revised, expected_version_id=scope.version_id)
        assert repository.get_scope_binding_version(scope.scope_id) == binding

    target, calls, requests = coordinator(
        canonical, monkeypatch, revise, audience=InterviewAudience(kind)
    )
    session = target.start(kind=kind, scope_id=scope.scope_id, mode="adaptive")
    assert len(requests) == 1
    assert calls == [], session


@pytest.mark.parametrize("position", ["before", "at", "after"])
def test_real_interview_rechecks_selected_expiry(canonical, monkeypatch, position):
    service, record = canonical[1], canonical[4]
    now = service.clock()
    expires = now + timedelta(days=1)
    expiring = service.create_manual_record(
        scope_id=record.scope_id,
        payload=WorkingContextPayload(
            subject="session.activity", value="Current draft"
        ),
        semantic_key=None,
        controls=record.controls,
        expires_at=expires,
    )

    def advance(request):
        assert expiring in request.existing_records
        offset = {"before": -1, "at": 0, "after": 1}[position]
        pin_dispatch_clock(monkeypatch, expires + timedelta(microseconds=offset))

    target, calls, requests = coordinator(
        canonical, monkeypatch, advance, clock=lambda: now
    )
    session = target.start(kind="personal", scope_id=record.scope_id, mode="adaptive")
    assert len(requests) == 1
    assert len(calls) == (1 if position == "before" else 0), session


@pytest.mark.parametrize("change", ["remap", "missing-binding", "corrupt-scope"])
def test_real_workspace_interview_rechecks_selected_mapping(
    canonical, monkeypatch, change
):
    repository, service, _registry, _protector, record = canonical
    scope = service.create_workspace_scope("workspace-original", "Original")
    scoped_record = ProfileRecord.model_validate(
        {
            **record.model_dump(mode="python"),
            "record_id": "workspace-record",
            "scope_id": scope.scope_id,
        }
    )
    repository.commit_record_version(scoped_record, expected_version_id=None)

    def changed(request):
        assert request.existing_records == (scoped_record,)
        if change == "remap":
            service.map_workspace_scope("workspace-replacement", scope.scope_id)
        else:
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                if change == "missing-binding":
                    connection.execute(
                        "DELETE FROM local_scope_bindings WHERE scope_id = ?",
                        (scope.scope_id,),
                    )
                else:
                    connection.execute(
                        "UPDATE encrypted_objects SET ciphertext = ? WHERE object_type = 'scope' AND object_id = ?",
                        (b"corrupt", scope.scope_id),
                    )

    target, calls, requests = coordinator(
        canonical, monkeypatch, changed, audience=InterviewAudience.WORKSPACE
    )
    session = target.start(kind="workspace", scope_id=scope.scope_id, mode="adaptive")
    assert len(requests) == 1
    assert calls == [], session


def test_real_interview_unselected_private_edit_does_not_block(canonical, monkeypatch):
    service, record = canonical[1], canonical[4]
    private = service.create_manual_record(
        scope_id=record.scope_id,
        payload=record.payload.model_copy(update={"subject": "other.subject"}),
        semantic_key=None,
        controls=record.controls.model_copy(
            update={"agent_visibility": AgentVisibility.USER_ONLY}
        ),
    )

    def edit(request):
        assert private not in request.existing_records
        service.archive_record(
            private.record_id, expected_version_id=private.version_id
        )

    target, calls, requests = coordinator(canonical, monkeypatch, edit)
    session = target.start(kind="personal", scope_id=record.scope_id, mode="adaptive")
    assert len(requests) == 1
    assert len(calls) == 1, session
