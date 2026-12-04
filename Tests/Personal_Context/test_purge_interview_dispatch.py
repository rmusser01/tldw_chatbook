"""Actual adaptive question egress joins genuine canonical read admission."""

from __future__ import annotations

import json
import sqlite3
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Personal_Context.test_interview_coordinator import _pack
from Tests.Personal_Context.test_purge_bootstrap import commit_barrier
from Tests.Personal_Context.test_purge_canonical_admission import (
    canonical as _canonical,
)
from Tests.Personal_Context.test_purge_canonical_admission import (
    installation as _installation,
)
from Tests.Personal_Context.test_purge_snapshot_identity import reference
from tldw_chatbook.Personal_Context.interview_coordinator import (
    ProfileInterviewCoordinator,
)
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.interview_provider import (
    ConfiguredModelQuestionProvider,
    FixedQuestionProvider,
    InterviewProviderError,
    InterviewProviderRequest,
)
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.lifecycle import PersonalContextLifecycle
from tldw_chatbook.Personal_Context.service import PersonalContextService

canonical = _canonical
installation = _installation


def provider(repository, call):
    return ConfiguredModelQuestionProvider(
        provider_id="openai",
        provider_label="OpenAI",
        model_id="test-model",
        call=call,
        canonical_repository=repository,
    )


def request(repository, record):
    identity = reference(repository)
    return InterviewProviderRequest(
        pack=_pack(),
        scope_id=record.scope_id,
        question_attempt=1,
        existing_records=(record,),
        dispatch_reference=PersonalContextService(
            repository
        ).capture_interview_dispatch_reference(
            scope_id=record.scope_id,
            audience=_pack().audience,
            owner=identity.owner,
            generation=identity.generation,
            existing_records=(record,),
        ),
    )


def answer():
    return {"question_id": "q-1", "topic": "preferences", "text": "What do you prefer?"}


@pytest.mark.parametrize("terminal", [False, True])
def test_committed_purge_prevents_actual_adaptive_call(canonical, terminal):
    repository, _service, registry, _protector, record = canonical
    calls, captured = [], request(repository, record)
    target = provider(repository, lambda **kwargs: calls.append(kwargs) or answer())
    commit_barrier(repository.db_path, registry, terminal=terminal)
    with pytest.raises(InterviewProviderError):
        target.next_question(captured)
    assert not calls


@pytest.mark.parametrize(
    "wrong", ["missing", "untyped", "profile", "generation", "path"]
)
def test_wrong_request_identity_prevents_egress(canonical, wrong):
    repository, _service, _registry, _protector, record = canonical
    captured, calls = request(repository, record), []
    identity = captured.dispatch_reference
    if wrong == "missing":
        identity = None
    elif wrong == "untyped":
        identity = SimpleNamespace(owner=identity.owner, generation=identity.generation)
    elif wrong == "profile":
        identity = replace(
            identity, owner=replace(identity.owner, profile_id="foreign")
        )
    elif wrong == "generation":
        identity = replace(identity, generation=identity.generation + 1)
    else:
        identity = replace(
            identity,
            owner=replace(
                identity.owner,
                canonical_db_path=str(repository.db_path.with_name("other.db")),
            ),
        )
    with pytest.raises(InterviewProviderError):
        provider(
            repository, lambda **kwargs: calls.append(kwargs) or answer()
        ).next_question(replace(captured, dispatch_reference=identity))
    assert not calls


@pytest.mark.parametrize("owner", [None, object()])
def test_unbound_provider_refuses_egress(canonical, owner):
    repository, _service, _registry, _protector, record = canonical
    calls = []
    with pytest.raises(InterviewProviderError, match="personal_context_unavailable"):
        provider(
            owner, lambda **kwargs: calls.append(kwargs) or answer()
        ).next_question(request(repository, record))
    assert not calls


def test_request_held_before_admission_cannot_send_after_purge(canonical, monkeypatch):
    repository, _service, registry, _protector, record = canonical
    captured, calls = request(repository, record), []
    held, release = threading.Event(), threading.Event()
    reached = []
    saved = repository.dispatch_sync

    @contextmanager
    def delayed(value):
        held.set()
        release.wait()
        reached.append(True)
        with saved(value):
            yield

    monkeypatch.setattr(repository, "dispatch_sync", delayed)
    target = provider(repository, lambda **kwargs: calls.append(kwargs) or answer())
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(target.next_question, captured)
        try:
            while not held.wait(0.05):
                if work.done():
                    work.result()
                    pytest.fail("request completed before dispatch admission")
            commit_barrier(repository.db_path, registry)
        finally:
            release.set()
        with pytest.raises(
            InterviewProviderError, match="personal_context_unavailable"
        ):
            work.result(timeout=5)
    assert reached == [True]
    assert not calls


@pytest.mark.parametrize("hold", ["call", "close"])
def test_admitted_call_and_response_close_drain_before_purge(canonical, hold):
    repository, _service, registry, _protector, record = canonical
    captured = request(repository, record)
    held, release, closed = threading.Event(), threading.Event(), threading.Event()

    class Response(dict):
        def close(self):
            if hold == "close":
                held.set()
                assert release.wait(4)
            closed.set()

    def call(**_kwargs):
        if hold == "call":
            held.set()
            assert release.wait(4)
        return Response(answer())

    target = provider(repository, call)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(target.next_question, captured)
        try:
            assert held.wait(3)
            with (
                pytest.raises(ProfileLockedError),
                PersonalContextLifecycle(
                    state_repository=registry.state_repository, timeout=0
                ).mutation(captured.dispatch_reference.owner),
            ):
                pytest.fail("purge entered admitted adaptive transport lifetime")
        finally:
            release.set()
        assert work.result(timeout=5).question_id == "q-1"
    assert closed.is_set()
    commit_barrier(repository.db_path, registry)


def test_provider_failure_releases_lease_and_retry_reacquires(canonical):
    repository, _service, registry, _protector, record = canonical
    captured, calls = request(repository, record), []

    def call(**_kwargs):
        calls.append(True)
        raise RuntimeError("disposable-provider-error")

    target = provider(repository, call)
    with pytest.raises(InterviewProviderError):
        target.next_question(captured)
    commit_barrier(repository.db_path, registry)
    with pytest.raises(InterviewProviderError):
        target.next_question(captured)
    assert calls == [True]


def test_real_coordinator_pins_draft_owner_with_payload(canonical):
    repository, service, registry, _protector, record = canonical
    captured, calls = reference(repository), []

    def current_identity():
        manifest = service.get_manifest()
        return manifest.profile_id, manifest.purge_generation

    drafts = InterviewDraftRepository.memory_only(
        owner=captured.owner,
        generation=captured.generation,
        lifecycle=registry.lifecycle,
        identity_provider=current_identity,
    )
    target = provider(repository, lambda **kwargs: calls.append(kwargs) or answer())
    saved, requests = target.next_question, []

    def observed(value):
        requests.append(value)
        return saved(value)

    target.next_question = observed
    coordinator = ProfileInterviewCoordinator(
        service=service,
        drafts=drafts,
        fixed_provider=FixedQuestionProvider(_pack()),
        adaptive_provider=target,
    )
    session = coordinator.start(
        kind="personal", scope_id=record.scope_id, mode="adaptive"
    )
    assert session.question.question_id == "q-1"
    assert (
        replace(requests[0].dispatch_reference, records=None, interview_scope=None)
        == captured
    )
    assert requests[0].existing_records == (record,)
    assert len(calls) == 1


def test_answered_request_keeps_original_identity_after_genuine_removal(
    canonical, monkeypatch
):
    repository, service, registry, _protector, record = canonical
    captured, calls, requests = reference(repository), [], []
    held, release = threading.Event(), threading.Event()
    canary = "I prefer concise explanations with a short example."

    def current_identity():
        manifest = service.get_manifest()
        return manifest.profile_id, manifest.purge_generation

    drafts = InterviewDraftRepository.memory_only(
        owner=captured.owner,
        generation=captured.generation,
        lifecycle=registry.lifecycle,
        identity_provider=current_identity,
    )
    target = provider(repository, lambda **kwargs: calls.append(kwargs) or answer())
    saved = target.next_question

    def observed(value):
        requests.append(value)
        return saved(value)

    monkeypatch.setattr(target, "next_question", observed)
    coordinator = ProfileInterviewCoordinator(
        service=service,
        drafts=drafts,
        fixed_provider=FixedQuestionProvider(_pack()),
        adaptive_provider=target,
    )
    session = coordinator.start(
        kind="personal", scope_id=record.scope_id, mode="adaptive"
    )
    assert session.question.question_id == "q-1"
    admit = repository.dispatch_sync

    @contextmanager
    def delayed(value):
        held.set()
        release.wait()
        with admit(value):
            yield

    monkeypatch.setattr(repository, "dispatch_sync", delayed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(coordinator.answer, session.session_id, canary)
        try:
            while not held.wait(0.05):
                if work.done():
                    work.result()
                    pytest.fail("answer completed before dispatch admission")
            service.remove_local_profile(confirm_only_copy=True)
        finally:
            release.set()
        with pytest.raises(ProfileLockedError):
            work.result(timeout=5)
    assert (
        replace(requests[-1].dispatch_reference, records=None, interview_scope=None)
        == captured
    )
    assert requests[-1].turns[0].answer == canary
    assert requests[-1].existing_records == (record,)
    assert len(calls) == 1
    assert canary not in json.dumps(calls)


@pytest.mark.parametrize("failure", ["call", "adapter_error", "malformed", "close"])
def test_failed_transport_and_validation_are_closed_and_content_safe(
    canonical, failure
):
    repository, _service, registry, _protector, record = canonical
    captured, closed = request(repository, record), []
    canary = "DISPOSABLE_PRIVATE_INTERVIEW_CONTENT"

    class Response(dict):
        def close(self):
            closed.append(True)
            if failure == "close":
                raise RuntimeError(canary)

    def call(**_kwargs):
        if failure == "call":
            raise RuntimeError(canary)
        if failure == "adapter_error":
            raise InterviewProviderError(canary)
        return Response({"question_id": canary} if failure == "malformed" else answer())

    with pytest.raises(InterviewProviderError) as caught:
        provider(repository, call).next_question(captured)
    assert canary not in "".join(traceback.format_exception(caught.value))
    assert closed == ([] if failure in {"call", "adapter_error"} else [True])
    commit_barrier(repository.db_path, registry)


def test_real_launch_dispatcher_and_response_close_are_sql_free(canonical, monkeypatch):
    from tldw_chatbook.Chat import Chat_Functions
    from tldw_chatbook.Personal_Context import interview_launch
    from tldw_chatbook.Sync_Interop import sync_state_repository

    repository, service, registry, _protector, record = canonical
    connections, control_connections, calls, closed = [], [], [], []
    captured = reference(repository)
    saved = repository._connect

    def observed(*args, **kwargs):
        connection = saved(*args, **kwargs)
        connections.append(connection)
        return connection

    saved_control = sync_state_repository.connect_private_sqlite

    def observed_control(*args, **kwargs):
        connection = saved_control(*args, **kwargs)
        control_connections.append(connection)
        return connection

    def verify_admission():
        assert connections
        assert control_connections
        for connection in connections + control_connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")
        with (
            pytest.raises(ProfileLockedError),
            registry.lifecycle.mutation(captured.owner),
        ):
            pytest.fail("dispatcher or response close lost the read lease")

    class Response(dict):
        def close(self):
            verify_admission()
            closed.append(True)

    def handler(**kwargs):
        verify_admission()
        calls.append(kwargs)
        return Response(
            dict(answer(), topic=interview_launch._pack("personal").coverage_topics[1])
        )

    monkeypatch.setitem(Chat_Functions.API_CALL_HANDLERS, "openai", handler)
    monkeypatch.setattr(
        "tldw_chatbook.config.get_runtime_config_snapshot",
        lambda: SimpleNamespace(values={}),
    )
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_session_settings.build_default_console_session_settings",
        lambda _values: SimpleNamespace(provider="OpenAI", model="test-model"),
    )

    class UnavailableDraftProtector:
        def load_or_create(self, _reference):
            raise RuntimeError("disposable-custody-unavailable")

    monkeypatch.setattr(
        interview_launch, "KeyringProfileKeyProtector", UnavailableDraftProtector
    )
    app = SimpleNamespace(get_personal_context_service=lambda **_kwargs: service)
    screen = interview_launch.build_profile_interview_screen(
        app,
        interview_launch.ProfileInterviewLaunchRequest(
            kind="personal",
            scope_id=record.scope_id,
            mode="adaptive",
        ),
    )
    assert screen._coordinator._draft_owner == captured.owner
    assert screen._coordinator._draft_generation == captured.generation
    assert screen._coordinator._adaptive._canonical is repository
    monkeypatch.setattr(repository, "_connect", observed)
    monkeypatch.setattr(
        sync_state_repository, "connect_private_sqlite", observed_control
    )
    session = screen._coordinator.start(
        kind="personal",
        scope_id=record.scope_id,
        mode="adaptive",
    )
    assert session.provider_error is None
    assert session.question.question_id == "q-1"
    assert len(calls) == 1
    assert calls[0]["model"] == "test-model"
    assert calls[0]["streaming"] is False
    assert calls[0].get("tools") is None
    assert calls[0]["response_format"] == {"type": "json_object"}
    payload = json.loads(calls[0]["input_data"][1]["content"])
    assert payload["eligible_existing_records"] == [record.model_dump(mode="json")]
    assert "dispatch_reference" not in payload
    assert closed == [True]
    commit_barrier(repository.db_path, registry)
