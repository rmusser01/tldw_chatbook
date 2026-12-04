"""Original automatic sends must not outlive selected record eligibility."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import datetime, timedelta

import pytest
from tldw_profile_core import (
    AgentVisibility,
    ProfileRecord,
    SemanticKey,
    WorkingContextPayload,
)

from Tests.Agents.test_personal_context_purge_dispatch import agent, config, reply, run
from Tests.Agents.test_personal_context_purge_dispatch import canonical as _canonical
from Tests.Agents.test_personal_context_purge_dispatch import (
    installation as _installation,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    private_settings as _private_settings,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    record_factory as _record_factory,
)
from Tests.Agents.test_personal_context_purge_dispatch import snapshot as _snapshot
from Tests.fixtures.agent_dispatch_resources import owned_agent_databases  # noqa: F401
from tldw_chatbook.Agents import model_retry
from tldw_chatbook.Agents.agent_models import RUN_DONE, RUN_ERROR
from tldw_chatbook.Chat.Chat_Deps import ChatRateLimitError
from tldw_chatbook.Personal_Context import repository as repository_module
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
)
from tldw_chatbook.Personal_Context.service import RecordMutation

canonical = _canonical
installation = _installation
private_settings = _private_settings
record_factory = _record_factory
snapshot = _snapshot
pytestmark = pytest.mark.bootstrap_profile


def make_private(service, record):
    return service.update_record(
        record.record_id,
        RecordMutation(
            controls=record.controls.model_copy(
                update={"agent_visibility": AgentVisibility.USER_ONLY}
            )
        ),
        expected_version_id=record.version_id,
    )


def pin_dispatch_clock(monkeypatch, at):
    class DispatchTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return at if tz is None else at.astimezone(tz)

    monkeypatch.setattr(repository_module, "datetime", DispatchTime)


def expiring_snapshot(canonical):
    _repository, service, _registry, _protector, record = canonical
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
    service.set_runtime_enabled(True)
    captured = ProfileContextService(service, clock=lambda: now).build_snapshot(
        ProfileContextRequest(
            current_user_text="question", available_input_tokens=20000
        )
    )
    assert captured.serialized_block
    assert expiring.version_id in captured.source_version_ids
    return captured, now, expires


@pytest.mark.parametrize("change", ["private", "archive", "delete"])
def test_selected_record_change_prevents_actual_captured_send(
    tmp_path, canonical, snapshot, change
):
    repository, service, _registry, _protector, record = canonical
    calls = []
    if change == "private":
        make_private(service, record)
    elif change == "archive":
        service.archive_record(record.record_id, expected_version_id=record.version_id)
    else:
        service.delete_record(record.record_id, expected_version_id=record.version_id)

    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), repository),
        config(snapshot),
    )

    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


def test_head_only_privacy_update_prevents_send_without_manifest_change(
    tmp_path, canonical, snapshot
):
    repository, service, _registry, _protector, record = canonical
    manifest_version = repository.get_manifest().current_version_id
    private = ProfileRecord.model_validate(
        {
            **record.model_dump(mode="python"),
            "version_id": "head-only-private-version",
            "parent_version_id": record.version_id,
            "updated_at": service.clock(),
            "controls": record.controls.model_copy(
                update={"agent_visibility": AgentVisibility.USER_ONLY}
            ),
        }
    )
    repository.commit_record_version(private, expected_version_id=record.version_id)
    assert repository.get_manifest().current_version_id == manifest_version
    calls = []

    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), repository),
        config(snapshot),
    )

    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_selected_current_record_must_remain_authentic_before_actual_send(
    tmp_path, canonical, snapshot, damage
):
    repository, _service, _registry, _protector, record = canonical
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        if damage == "missing":
            connection.execute(
                "DELETE FROM object_heads WHERE object_type = 'record' AND object_id = ?",
                (record.record_id,),
            )
        else:
            connection.execute(
                "UPDATE encrypted_objects SET ciphertext = ? "
                "WHERE object_type = 'record' AND object_id = ?",
                (b"corrupt", record.record_id),
            )
    calls = []

    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), repository),
        config(snapshot),
    )

    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


@pytest.mark.parametrize("position", ["before", "at", "after"])
def test_selected_expiry_is_rechecked_at_actual_send(
    tmp_path, canonical, monkeypatch, position
):
    repository = canonical[0]
    captured, _now, expires = expiring_snapshot(canonical)
    delta = {"before": -1, "at": 0, "after": 1}[position]
    pin_dispatch_clock(monkeypatch, expires + timedelta(microseconds=delta))
    calls = []

    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), repository),
        config(captured),
    )

    assert calls == ([True] if position == "before" else []), outcome
    assert outcome.status == (RUN_DONE if position == "before" else RUN_ERROR)


def test_actual_retry_refuses_selected_record_changed_after_first_attempt(
    tmp_path, canonical, snapshot, monkeypatch
):
    repository, service, _registry, _protector, record = canonical
    calls, backoffs = [], []

    def call(**_kwargs):
        calls.append(True)
        raise ChatRateLimitError("disposable-transient-failure")

    def backoff(*_args, **_kwargs):
        if not backoffs:
            make_private(service, record)
        backoffs.append(True)
        return 0

    monkeypatch.setattr(model_retry, "retry_delay_seconds", backoff)
    outcome = run(agent(tmp_path, call, repository), config(snapshot))

    assert calls == [True], outcome
    assert backoffs == [True]


def test_original_unchanged_selected_record_permits_actual_send(
    tmp_path, canonical, snapshot
):
    calls = []

    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), canonical[0]),
        config(snapshot),
    )

    assert calls == [True]
    assert outcome.status == RUN_DONE


def test_actual_send_refuses_unfinished_record_authority(tmp_path, canonical, snapshot):
    calls = []
    unfinished = replace(snapshot.dispatch_reference, records=None)
    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), canonical[0]),
        config(snapshot, personal_context_dispatch_reference=unfinished),
    )
    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


def test_unselected_private_record_edit_does_not_invalidate_actual_send(
    tmp_path, canonical
):
    repository, service, _registry, _protector, record = canonical
    private = service.create_manual_record(
        scope_id=record.scope_id,
        payload=record.payload.model_copy(update={"subject": "other.subject"}),
        semantic_key=None,
        controls=record.controls.model_copy(
            update={"agent_visibility": AgentVisibility.USER_ONLY}
        ),
    )
    service.set_runtime_enabled(True)
    captured = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(
            current_user_text="question", available_input_tokens=20000
        )
    )
    assert private.version_id not in captured.source_version_ids
    service.archive_record(private.record_id, expected_version_id=private.version_id)
    calls = []
    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), repository),
        config(captured),
    )
    assert calls == [True], outcome
    assert outcome.status == RUN_DONE


def test_overridden_record_with_shared_version_can_change_without_blocking_send(
    tmp_path, canonical
):
    repository, service, _registry, _protector, record = canonical
    workspace = service.create_workspace_scope("selected-workspace", "Selected")
    override = ProfileRecord.model_validate(
        {
            **record.model_dump(mode="python"),
            "record_id": "workspace-override",
            "scope_id": workspace.scope_id,
        }
    )
    repository.commit_record_version(override, expected_version_id=None)
    service.set_runtime_enabled(True)
    captured = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(
            current_user_text="question",
            active_workspace_id="selected-workspace",
            available_input_tokens=20000,
        )
    )
    assert tuple(item.record_id for item in captured.dispatch_reference.records) == (
        override.record_id,
    )
    assert override.version_id == record.version_id
    make_private(service, record)
    calls = []
    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), repository),
        config(captured),
    )
    assert calls == [True], outcome
    assert outcome.status == RUN_DONE


def test_request_held_before_admission_rechecks_selected_record(
    tmp_path, canonical, snapshot, monkeypatch
):
    repository, service, _registry, _protector, record = canonical
    entered, release = threading.Event(), threading.Event()
    saved = repository.dispatch_sync
    calls = []

    @contextmanager
    def held(reference):
        entered.set()
        release.wait()
        with saved(reference):
            yield

    monkeypatch.setattr(repository, "dispatch_sync", held)
    target = agent(
        tmp_path, lambda **_kwargs: calls.append(True) or reply(), repository
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(run, target, config(snapshot))
        try:
            assert entered.wait(30)
            make_private(service, record)
        finally:
            release.set()
        outcome = work.result(timeout=30)
    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


def test_unselected_overridden_expiry_does_not_block_actual_send(
    tmp_path, canonical, monkeypatch
):
    repository, service, _registry, _protector, record = canonical
    now = service.clock()
    expires = now + timedelta(days=1)
    semantic = SemanticKey(namespace="working_context", subject="session.activity")
    global_record = service.create_manual_record(
        scope_id=record.scope_id,
        payload=WorkingContextPayload(subject="session.activity", value="Global draft"),
        semantic_key=semantic,
        controls=record.controls,
        expires_at=expires,
    )
    workspace = service.create_workspace_scope("expiry-workspace", "Expiry")
    service.create_manual_record(
        scope_id=workspace.scope_id,
        payload=WorkingContextPayload(
            subject="session.activity", value="Workspace draft"
        ),
        semantic_key=semantic,
        controls=record.controls,
        no_expiry=True,
    )
    service.set_runtime_enabled(True)
    captured = ProfileContextService(service, clock=lambda: now).build_snapshot(
        ProfileContextRequest(
            current_user_text="question",
            active_workspace_id="expiry-workspace",
            available_input_tokens=20000,
        )
    )
    assert global_record.version_id not in captured.source_version_ids
    pin_dispatch_clock(monkeypatch, expires)
    calls = []
    outcome = run(
        agent(tmp_path, lambda **_kwargs: calls.append(True) or reply(), repository),
        config(captured),
    )
    assert calls == [True], outcome
    assert outcome.status == RUN_DONE
