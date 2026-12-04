"""Captured automatic context must not outlive its local policy revisions."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager

import pytest

from Tests.Agents.test_personal_context_purge_dispatch import (
    agent,
    config,
    reply,
    run,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    canonical as _canonical,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    installation as _installation,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    private_settings as _private_settings,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    record_factory as _record_factory,
)
from Tests.Agents.test_personal_context_purge_dispatch import (
    snapshot as _snapshot,
)
from Tests.fixtures.agent_dispatch_resources import owned_agent_databases  # noqa: F401
from tldw_chatbook.Agents import model_retry
from tldw_chatbook.Agents.agent_models import RUN_DONE, RUN_ERROR
from tldw_chatbook.Chat.Chat_Deps import ChatRateLimitError
from tldw_chatbook.Personal_Context.context_service import (
    ProfileContextRequest,
    ProfileContextService,
)
from tldw_chatbook.Personal_Context.purge_models import PersonalContextDispatchReference
from tldw_chatbook.Personal_Context.runtime_policy import (
    GLOBAL_POLICY_ID,
    AgentAuthority,
)

canonical = _canonical
installation = _installation
private_settings = _private_settings
record_factory = _record_factory
snapshot = _snapshot
pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("change", ["disable", "disable-enable", "scope"])
def test_committed_policy_change_prevents_captured_agent_send(
    tmp_path, canonical, snapshot, change
):
    repository, service, _registry, _protector, _record = canonical
    calls = []
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), repository
    )
    if change == "scope":
        service.set_scope_authority(
            service.list_scopes()[0].scope_id, AgentAuthority.READ_ONLY
        )
    else:
        service.set_runtime_enabled(False)
        if change == "disable-enable":
            service.set_runtime_enabled(True)

    outcome = run(target, config(snapshot))

    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


def test_original_current_policy_allows_captured_agent_send(
    tmp_path, canonical, snapshot
):
    calls = []
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), canonical[0]
    )

    outcome = run(target, config(snapshot))

    assert outcome.status == RUN_DONE
    assert snapshot.serialized_block in calls[0]["messages_payload"][0]["content"]


@pytest.mark.parametrize("workspace", [False, True])
def test_current_explicit_scope_policy_and_binding_allow_actual_agent_send(
    tmp_path, canonical, workspace
):
    repository, service, _registry, _protector, _record = canonical
    service.set_runtime_enabled(True)
    workspace_id = "workspace-current" if workspace else None
    scope = (
        service.create_workspace_scope(workspace_id, "Current")
        if workspace
        else service.list_scopes()[0]
    )
    service.set_scope_authority(scope.scope_id, AgentAuthority.READ_ONLY)
    captured = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(
            current_user_text="question",
            available_input_tokens=20000,
            active_workspace_id=workspace_id,
        )
    )
    assert captured.serialized_block
    calls = []

    outcome = run(
        agent(tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), repository),
        config(captured),
    )

    assert outcome.status == RUN_DONE
    assert captured.serialized_block in calls[0]["messages_payload"][0]["content"]


def test_committed_workspace_remap_prevents_captured_agent_send(tmp_path, canonical):
    repository, service, _registry, _protector, _record = canonical
    service.set_runtime_enabled(True)
    scope = service.create_workspace_scope("workspace-original", "Original")
    captured = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(
            current_user_text="question",
            available_input_tokens=20000,
            active_workspace_id="workspace-original",
        )
    )
    assert captured.serialized_block
    calls = []
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), repository
    )
    service.map_workspace_scope("workspace-replacement", scope.scope_id)

    outcome = run(target, config(captured))

    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


def test_owner_only_reference_cannot_authorize_automatic_block(
    tmp_path, canonical, snapshot
):
    original = snapshot.dispatch_reference
    unbound = PersonalContextDispatchReference(original.owner, original.generation)
    calls = []
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), canonical[0]
    )

    outcome = run(target, config(snapshot, personal_context_dispatch_reference=unbound))

    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


def test_actual_retry_refuses_policy_changed_after_first_attempt(
    tmp_path, canonical, snapshot, monkeypatch
):
    repository, service, _registry, _protector, _record = canonical
    calls, backoffs = [], []

    def call(**_kwargs):
        calls.append(True)
        raise ChatRateLimitError("disposable-transient-failure")

    def backoff(*_args, **_kwargs):
        backoffs.append(True)
        service.set_runtime_enabled(False)
        return 0

    monkeypatch.setattr(model_retry, "retry_delay_seconds", backoff)
    outcome = run(agent(tmp_path, call, repository), config(snapshot))

    assert calls == [True], outcome
    assert backoffs == [True]


@pytest.mark.parametrize("metadata", ["global", "scope", "binding"])
def test_corrupt_current_authority_prevents_captured_agent_send(
    tmp_path, canonical, metadata
):
    repository, service, _registry, _protector, _record = canonical
    service.set_runtime_enabled(True)
    scope = service.list_scopes()[0]
    workspace = None
    if metadata == "binding":
        workspace = "workspace-original"
        scope = service.create_workspace_scope(workspace, "Original")
    elif metadata == "scope":
        service.set_scope_authority(scope.scope_id, AgentAuthority.READ_ONLY)
    captured = ProfileContextService(service).build_snapshot(
        ProfileContextRequest(
            current_user_text="question",
            available_input_tokens=20000,
            active_workspace_id=workspace,
        )
    )
    assert captured.serialized_block
    object_type = "scope_binding" if metadata == "binding" else "runtime_policy"
    object_id = GLOBAL_POLICY_ID if metadata == "global" else scope.scope_id
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute(
            "UPDATE encrypted_objects SET ciphertext = ? "
            "WHERE object_type = ? AND object_id = ?",
            (b"corrupt", object_type, object_id),
        )
    calls = []
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), repository
    )

    outcome = run(target, config(captured))

    assert calls == [], outcome
    assert outcome.status == RUN_ERROR


def test_actual_request_held_before_admission_rechecks_committed_policy(
    tmp_path, canonical, snapshot, monkeypatch
):
    repository, service, _registry, _protector, _record = canonical
    entered, release = threading.Event(), threading.Event()
    calls = []
    saved = repository.dispatch_sync

    @contextmanager
    def held(reference):
        entered.set()
        assert release.wait(8)
        with saved(reference):
            yield

    monkeypatch.setattr(repository, "dispatch_sync", held)
    target = agent(
        tmp_path, lambda **kwargs: calls.append(kwargs) or reply(), repository
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(run, target, config(snapshot))
        try:
            assert entered.wait(4)
            service.set_runtime_enabled(False)
        finally:
            release.set()
        outcome = work.result(timeout=8)

    assert calls == [], outcome
    assert outcome.status == RUN_ERROR
