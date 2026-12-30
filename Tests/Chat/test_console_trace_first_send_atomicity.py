"""Trace-provenance recovery coverage for durable first sends."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from Tests.Chat.test_console_first_send_atomicity import _controller
from Tests.Chat.test_console_dispatch_recovery import _restored_store
from tldw_chatbook.Chat import console_automatic_submission
from tldw_chatbook.Chat import console_chat_controller as controller_module
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import (
    ConsoleChatController,
    ConsoleSubmitResult,
)
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_context_policy import ConsoleContextPolicyOverrides
from tldw_chatbook.Chat.console_endpoint_provenance import (
    EPHEMERAL_SESSION_ENDPOINT_OMITTED,
    ConsoleEndpointProvenance,
)
from tldw_chatbook.Chat.console_exchange_capture import capture_from_blob
from tldw_chatbook.Chat.console_library_destination import resolve_console_destination
from tldw_chatbook.Chat.console_library_policy import (
    ConsoleAssistantLibraryAccess,
    ConsoleLibraryPolicyCandidate,
)
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    ConsoleProviderStreamSignals,
)
from tldw_chatbook.Chat.console_prompt_queue_coordinator import _PromptChain
from tldw_chatbook.Chat.console_session_endpoint_policy import (
    ConsoleEphemeralEndpointPolicy,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.console_settings_apply import (
    ConsoleSettingsAction,
    ConsoleSettingsDraftState,
    ConsoleSettingsSubmission,
    ConsoleSettingsSurface,
)
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleRequestRoute,
    ConsoleTraceCaptureMode,
    TraceProvenancePersistenceError,
)
from tldw_chatbook.Chat.console_trace_runtime import ConsoleTraceBoundaryFactory
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ConsoleTurnPreparationState,
    preparation_actions,
)
from tldw_chatbook.Chat.prompt_history import PromptHistory


# Real controller sends retain the configuration admitted at collection time,
# just like the shared fixture's defining first-send atomicity module.
pytestmark = pytest.mark.bootstrap_profile


def _force_capture_on(monkeypatch: pytest.MonkeyPatch) -> None:
    original_preparation = controller_module.ConsoleTurnPreparation

    def capture_on_preparation(**kwargs: Any):
        kwargs["capture_mode"] = ConsoleTraceCaptureMode.CAPTURE_ON
        return original_preparation(**kwargs)

    monkeypatch.setattr(
        controller_module,
        "ConsoleTurnPreparation",
        capture_on_preparation,
    )


def _record_provider_entries(
    controller: ConsoleChatController,
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    async def stream(**kwargs: Any) -> ConsoleSubmitResult:
        before_provider_dispatch = kwargs["before_provider_dispatch"]
        assert callable(before_provider_dispatch)
        await before_provider_dispatch()
        entries.append(kwargs)
        return ConsoleSubmitResult(True, True)

    monkeypatch.setattr(controller, "_stream_assistant_response", stream)
    return entries


@pytest.mark.asyncio
async def test_a_branch_change_during_the_provider_check_pauses_the_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-59129: a first send, too, is only sent with its own question."""
    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
        earlier = store.append_message("session-1", role=role, content="Earlier")
    resolve = controller._resolve_for_send_bounded

    async def swipe_away_during(selection):
        resolution = await resolve(selection)
        store.set_active_leaf("session-1", earlier.id)
        return resolution

    with monkeypatch.context() as slow:
        slow.setattr(controller, "_resolve_for_send_bounded", swipe_away_during)
        result = await controller.submit_draft("hello", session_id="session-1")

    assert entries == []
    assert result.accepted is False
    paused = store.preparation_for_session("session-1")
    assert paused.preparation_id == result.preparation_id
    assert paused.pause_kind is ConsolePreparationPauseKind.QUESTION_NOT_SHOWN
    store.set_active_leaf("session-1", paused.transient_user_message_id)

    resumed = await controller.retry_library_preparation(paused.preparation_id)

    assert resumed.accepted is True
    assert len(entries) == 1


async def _held_without_its_question(controller, store, monkeypatch, *, step, earlier):
    """Send "hello" and leave its branch during ``step``: the send is held."""
    real = getattr(controller, step)

    async def swipe_away_during(*args, **kwargs):
        result = await real(*args, **kwargs)
        store.set_active_leaf("session-1", earlier.id)
        return result

    with monkeypatch.context() as slow:
        slow.setattr(controller, step, swipe_away_during)
        await controller.submit_draft("hello", session_id="session-1")
    held = store.preparation_for_session("session-1")
    assert held.pause_kind is ConsolePreparationPauseKind.QUESTION_NOT_SHOWN
    return held


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["hook", "emergency stop", "cancelled"])
@pytest.mark.parametrize(
    "kind",
    [
        ConsolePreparationPauseKind.QUESTION_NOT_SHOWN,
        ConsolePreparationPauseKind.DESTINATION_CHANGED,
    ],
)
async def test_a_retried_send_that_is_refused_leaves_the_chat_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind, why
) -> None:
    """TASK-59129: a retry goes on from COMMITTING, which could not be abandoned."""
    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
        earlier = store.append_message("session-1", role=role, content="Earlier")
    held = await _held_without_its_question(
        controller,
        store,
        monkeypatch,
        step="_resolve_for_send_bounded",
        earlier=earlier,
    )
    store.set_active_leaf("session-1", held.transient_user_message_id)
    controller._pause_prepared_commit(held.preparation_id, kind)

    async def refuse(*_args, **_kwargs):
        if why == "cancelled":
            raise asyncio.CancelledError
        if why == "hook":
            return SimpleNamespace(blocked=True, reason="not allowed", context="")
        return "Emergency stop is on."

    with monkeypatch.context() as refusing:
        if why == "emergency stop":
            refusing.setattr(
                console_automatic_submission, "emergency_stop_turn_refusal", refuse
            )
        else:
            refusing.setattr(controller, "_legacy_submission_hook_input", refuse)
        refused = await controller.retry_library_preparation(held.preparation_id)

    assert refused.accepted is False
    assert entries == []
    assert store.preparation_for_session("session-1") is None
    assert store.session_draft("session-1") == "hello"
    following = await controller.submit_draft("next", session_id="session-1")
    assert following.accepted is True, following.visible_copy
    assert len(entries) == 1


def _refuse_early(patch, controller, store, why):
    """Refuse the next send before anything marks its question as failed."""

    async def not_admitted(*_args, **_kwargs):
        return "Review hooks first.", None

    async def fail(*_args, **_kwargs):
        raise RuntimeError("no hook store")

    if why == "captures":
        patch.setattr(store, "capture_quiescent", lambda _session_id: True)
    else:
        patch.setattr(
            controller,
            "_submission_hook_admission",
            not_admitted if why == "hook admission" else fail,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["hook admission", "captures", "error"])
@pytest.mark.parametrize(
    "kind",
    [
        ConsolePreparationPauseKind.QUESTION_NOT_SHOWN,
        ConsolePreparationPauseKind.DESTINATION_CHANGED,
        ConsolePreparationPauseKind.CONTEXT_COMPACTION,
    ],
)
async def test_a_continued_send_that_is_refused_early_is_held_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind, why
) -> None:
    """TASK-59129: left COMMITTING or READY, it locked the chat without a card."""
    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
        earlier = store.append_message("session-1", role=role, content="Earlier")
    held = await _held_without_its_question(
        controller,
        store,
        monkeypatch,
        step="_resolve_for_send_bounded",
        earlier=earlier,
    )
    question = held.transient_user_message_id
    store.set_active_leaf("session-1", question)
    controller._pause_prepared_commit(held.preparation_id, kind)
    compaction = kind is ConsolePreparationPauseKind.CONTEXT_COMPACTION
    hold = object()
    if compaction:
        controller._context_compaction_holds[held.preparation_id] = hold
    go_on = (
        controller.send_without_compacting
        if compaction
        else controller.retry_library_preparation
    )
    store._session_or_raise("session-1").draft = "typed meanwhile"

    with monkeypatch.context() as refusing:
        _refuse_early(refusing, controller, store, why)
        refused = await go_on(held.preparation_id)

    assert refused.accepted is False
    assert entries == []
    again = store.preparation_for_session("session-1")
    assert again.preparation_id == held.preparation_id
    assert again.state is ConsoleTurnPreparationState.PAUSED
    assert again.pause_kind is (
        kind if compaction else ConsolePreparationPauseKind.PERSISTENCE
    )
    # The compaction card alone keeps this send's text and attachments.
    assert controller.context_compaction_hold(held.preparation_id) is (
        hold if compaction else None
    )
    assert store.get_message(question).status != "failed"
    assert store.session_draft("session-1") == "typed meanwhile"

    sent = await go_on(held.preparation_id)

    assert sent.accepted is True, sent.visible_copy
    assert len(entries) == 1
    assert store.preparation_for_session("session-1") is None
    assert [
        row.content for row in store.messages_for_session("session-1")
    ].count("hello") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("typed", "draft"), [("typed meanwhile", "typed meanwhile"), ("  \n", "hello")]
)
async def test_a_dropped_retry_keeps_the_text_typed_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, typed, draft
) -> None:
    """TASK-59129: a send without a draft revision must not replace a newer draft."""
    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
        earlier = store.append_message("session-1", role=role, content="Earlier")
    held = await _held_without_its_question(
        controller,
        store,
        monkeypatch,
        step="_resolve_for_send_bounded",
        earlier=earlier,
    )
    assert held.input_draft_revision is None
    store.set_active_leaf("session-1", held.transient_user_message_id)
    store._session_or_raise("session-1").draft = typed

    async def blocked(*_args, **_kwargs):
        return SimpleNamespace(blocked=True, reason="not allowed", context="")

    monkeypatch.setattr(controller, "_legacy_submission_hook_input", blocked)
    await controller.retry_library_preparation(held.preparation_id)

    assert store.preparation_for_session("session-1") is None
    assert store.session_draft("session-1") == draft


@pytest.mark.asyncio
async def test_a_send_whose_commit_is_running_or_done_is_not_abandoned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-59129: only a send refused before its commit began is released."""
    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
        earlier = store.append_message("session-1", role=role, content="Earlier")
    held = await _held_without_its_question(
        controller,
        store,
        monkeypatch,
        step="_resolve_for_send_bounded",
        earlier=earlier,
    )
    controller._transition_preparation(
        held.preparation_id,
        ConsoleTurnPreparationState.PAUSED,
        ConsoleTurnPreparationState.COMMITTING,
    )
    store._durable_commit_in_flight[held.preparation_id] = object()

    controller._abandon_preparation(held.preparation_id)

    current = store.preparation_for_session("session-1")
    assert current.state is ConsoleTurnPreparationState.COMMITTING
    del store._durable_commit_in_flight[held.preparation_id]
    store._durable_commit_by_preparation[held.preparation_id] = object()
    controller._abandon_preparation(held.preparation_id)
    current = store.preparation_for_session("session-1")
    assert current.state is ConsoleTurnPreparationState.COMMITTING
    del store._durable_commit_by_preparation[held.preparation_id]
    controller._abandon_preparation(held.preparation_id)
    assert store.preparation_for_session("session-1") is None


@pytest.mark.asyncio
async def test_a_retry_after_the_last_question_check_adds_its_skill_notes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-59129: the send was held after its notes were written."""
    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
        earlier = store.append_message("session-1", role=role, content="Earlier")
    substitute = controller._apply_skill_substitution

    async def with_a_note(*args, **kwargs):
        messages, refuse, _notes, bindings, bundle = await substitute(*args, **kwargs)
        return messages, refuse, ("Skipped a skill.",), bindings, bundle

    monkeypatch.setattr(controller, "_apply_skill_substitution", with_a_note)
    held = await _held_without_its_question(
        controller, store, monkeypatch, step="_submission_hook_input", earlier=earlier
    )
    notes = [
        row.id
        for row in store.all_messages_for_session("session-1")
        if row.content == "Skipped a skill."
    ]
    assert len(notes) == 1
    store.set_active_leaf("session-1", notes[0])

    resumed = await controller.retry_library_preparation(held.preparation_id)

    assert resumed.accepted is True
    assert len(entries) == 1
    assert [
        row.content for row in store.messages_for_session("session-1")
    ].count("Skipped a skill.") == 1


@pytest.mark.asyncio
async def test_a_question_away_only_while_the_request_is_built_holds_the_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-59129: back before the last check, but the request was built without it."""
    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    for role in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT):
        earlier = store.append_message("session-1", role=role, content="Earlier")
    resolve = controller._resolve_for_send_bounded
    hook_input = controller._submission_hook_input
    question: list[str] = []

    async def swipe_away_during(selection):
        resolution = await resolve(selection)
        question.append(store.messages_for_session("session-1")[-1].id)
        store.set_active_leaf("session-1", earlier.id)
        return resolution

    async def swipe_back_during(*args, **kwargs):
        store.set_active_leaf("session-1", question[-1])
        return await hook_input(*args, **kwargs)

    monkeypatch.setattr(controller, "_resolve_for_send_bounded", swipe_away_during)
    monkeypatch.setattr(controller, "_submission_hook_input", swipe_back_during)

    result = await controller.submit_draft("hello", session_id="session-1")

    assert entries == []
    assert result.accepted is False
    held = store.preparation_for_session("session-1")
    assert held.pause_kind is ConsolePreparationPauseKind.QUESTION_NOT_SHOWN


@pytest.mark.asyncio
async def test_ephemeral_vllm_real_send_omits_target_from_checkpoint_trace_and_exchange(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live adapter gets the target; no SQLite sink does."""

    target = "http://127.0.0.1:9099/v1"
    configured = "http://127.0.0.1:8000/v1"
    initial = ConsoleSessionSettings(
        provider="vllm",
        model="local-model",
        base_url=configured,
        streaming=False,
    )
    db, store, controller, _old_gateway = _controller(
        tmp_path,
        initial_settings=initial,
    )
    store.adopt_session_ephemeral_endpoint(
        "session-1",
        settings=initial,
        policy=ConsoleEphemeralEndpointPolicy(
            provider="vllm",
            model="local-model",
            base_url=target,
        ),
    )
    checkpoint_rows: list[dict[str, object]] = []
    adapter_calls: list[dict[str, object]] = []

    def adapter(**kwargs: object) -> dict[str, object]:
        adapter_calls.append(dict(kwargs))
        row = (
            db.get_connection()
            .execute(
                "SELECT frozen_authority_json, resolved_destination_json "
                "FROM console_dispatch_checkpoints"
            )
            .fetchone()
        )
        assert row is not None
        checkpoint_rows.append(dict(row))
        return {"choices": [{"message": {"content": "done"}}]}

    gateway = ConsoleProviderGateway(
        chat_api_call_fn=adapter,
        trace_call_boundary_factory=ConsoleTraceBoundaryFactory(db),
    )

    async def resolve(selection):
        assert selection.base_url == target
        assert (
            selection.endpoint_provenance is ConsoleEndpointProvenance.EPHEMERAL_SESSION
        )
        resolution = ConsoleProviderResolution(
            provider="vllm",
            base_url=target,
            model="local-model",
            ready=True,
            execution_key="vllm",
            endpoint_provenance=selection.endpoint_provenance,
            streaming=False,
        )
        return replace(
            resolution,
            resolved_destination=resolve_console_destination(resolution),
        )

    gateway.resolve_for_send = resolve
    controller.provider_gateway = gateway
    controller.prompt_history = PromptHistory(tmp_path / "history.jsonl")
    signals = ConsoleProviderStreamSignals(exchange_capture_enabled=True)
    monkeypatch.setattr(
        controller,
        "_admit_capture_policy",
        lambda *_args, **_kwargs: signals,
    )
    _force_capture_on(monkeypatch)

    result = await controller.submit_draft(
        "send through the live-only endpoint",
        session_id="session-1",
    )

    assert result.accepted is True and result.provider_started is True
    assert len(adapter_calls) == 1
    assert adapter_calls[0]["api_base_url"] == target
    authority = json.loads(str(checkpoint_rows[0]["frozen_authority_json"]))
    destination = json.loads(str(checkpoint_rows[0]["resolved_destination_json"]))
    assert authority["provider_intent"]["endpoint"] is None
    assert destination["endpoint_identity"] == EPHEMERAL_SESSION_ENDPOINT_OMITTED
    assert signals.exchange_captures(), signals
    persisted_message = store.get_message(str(result.assistant_message_id))
    assert persisted_message.exchanges
    persisted_message_id = persisted_message.persisted_message_id
    assert persisted_message_id is not None
    rows = db.get_message_exchanges(persisted_message_id)
    assert len(rows) == 1
    capture = capture_from_blob(rows[0]["capture_blob"])
    assert capture.endpoint is None
    assert "api_base_url" not in capture.request
    assert {"api_base_url", "endpoint"}.issubset(capture.omitted_keys)
    trace_header = (
        db.get_connection()
        .execute(
            "SELECT route_identity, endpoint_identity, generation_parameters_json, "
            "adapter_defaults_json, response_format_json, reasoning_controls_json "
            "FROM console_trace_request_headers"
        )
        .fetchone()
    )
    assert trace_header is not None
    assert trace_header["route_identity"] == ConsoleRequestRoute.FRESH.value
    assert trace_header["endpoint_identity"] == EPHEMERAL_SESSION_ENDPOINT_OMITTED
    assert target not in str(tuple(trace_header))
    component_kinds = {
        str(row[0])
        for row in db.get_connection()
        .execute("SELECT component_kind FROM console_trace_header_components")
        .fetchall()
    }
    assert "api_base_url" not in component_kinds
    assert target not in "\n".join(db.get_connection().iterdump())


@pytest.mark.asyncio
@pytest.mark.parametrize("prefill_kind", ("pinned", "one_shot"))
async def test_durable_capture_on_prefill_binds_final_vector_to_direct_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prefill_kind: str,
) -> None:
    """Pinned and one-shot prefill must share one final trace/dispatch vector."""

    target = "http://127.0.0.1:9199/v1"
    configured = "http://127.0.0.1:8100/v1"
    prefill = f"{prefill_kind} response:"
    initial = ConsoleSessionSettings(
        provider="vllm",
        model="local-model",
        base_url=configured,
        streaming=False,
    )
    db, store, controller, _old_gateway = _controller(
        tmp_path,
        initial_settings=initial,
    )
    store.adopt_session_ephemeral_endpoint(
        "session-1",
        settings=initial,
        policy=ConsoleEphemeralEndpointPolicy(
            provider="vllm",
            model="local-model",
            base_url=target,
        ),
    )
    if prefill_kind == "pinned":
        store.set_session_pinned_prefill("session-1", prefill)
    else:
        store.set_session_one_shot_prefill("session-1", prefill)

    checkpoint_rows: list[dict[str, object]] = []
    adapter_calls: list[dict[str, object]] = []

    def adapter(**kwargs: object) -> dict[str, object]:
        adapter_calls.append(dict(kwargs))
        row = (
            db.get_connection()
            .execute(
                "SELECT frozen_authority_json, resolved_destination_json "
                "FROM console_dispatch_checkpoints"
            )
            .fetchone()
        )
        assert row is not None
        checkpoint_rows.append(dict(row))
        return {"choices": [{"message": {"content": "done"}}]}

    gateway = ConsoleProviderGateway(
        chat_api_call_fn=adapter,
        trace_call_boundary_factory=ConsoleTraceBoundaryFactory(db),
    )

    async def resolve(selection):
        resolution = ConsoleProviderResolution(
            provider="vllm",
            base_url=target,
            model="local-model",
            ready=True,
            execution_key="vllm",
            endpoint_provenance=selection.endpoint_provenance,
            streaming=False,
        )
        return replace(
            resolution,
            resolved_destination=resolve_console_destination(resolution),
        )

    gateway.resolve_for_send = resolve
    controller.provider_gateway = gateway
    controller.prompt_history = PromptHistory(tmp_path / "history.jsonl")
    signals = ConsoleProviderStreamSignals(exchange_capture_enabled=True)
    monkeypatch.setattr(
        controller,
        "_admit_capture_policy",
        lambda *_args, **_kwargs: signals,
    )
    _force_capture_on(monkeypatch)

    result = await controller.submit_draft(
        "send one durable direct-prefill request",
        session_id="session-1",
    )

    assert result.accepted is True
    assert result.provider_started is True
    assert len(adapter_calls) == 1
    assert adapter_calls[0]["api_base_url"] == target
    assert adapter_calls[0]["messages_payload"][-1] == {
        "role": "assistant",
        "content": prefill,
    }
    assistant = store.get_message(str(result.assistant_message_id))
    assert assistant.content == f"{prefill}done"
    authority = json.loads(str(checkpoint_rows[0]["frozen_authority_json"]))
    destination = json.loads(str(checkpoint_rows[0]["resolved_destination_json"]))
    assert authority["provider_intent"]["endpoint"] is None
    assert destination["endpoint_identity"] == EPHEMERAL_SESSION_ENDPOINT_OMITTED

    persisted_message_id = assistant.persisted_message_id
    assert persisted_message_id is not None
    exchange_rows = db.get_message_exchanges(persisted_message_id)
    assert len(exchange_rows) == 1
    capture = capture_from_blob(exchange_rows[0]["capture_blob"])
    assert capture.request["messages_payload"][-1] == {
        "role": "assistant",
        "content": prefill,
    }
    assert capture.endpoint is None
    assert "api_base_url" not in capture.request
    assert {"api_base_url", "endpoint"}.issubset(capture.omitted_keys)
    trace_header = (
        db.get_connection()
        .execute(
            "SELECT route_identity, endpoint_identity "
            "FROM console_trace_request_headers"
        )
        .fetchone()
    )
    assert trace_header is not None
    assert trace_header["route_identity"] == ConsoleRequestRoute.DIRECT_PREFILL.value
    assert trace_header["endpoint_identity"] == EPHEMERAL_SESSION_ENDPOINT_OMITTED
    artifacts = tuple(
        json.loads(bytes(row[0]))
        for row in db.get_connection()
        .execute("SELECT sanitized_bytes FROM console_trace_artifacts")
        .fetchall()
    )
    assert {"role": "assistant", "content": prefill} in artifacts
    assert target not in "\n".join(db.get_connection().iterdump())


@pytest.mark.asyncio
async def test_ephemeral_vllm_checkpoint_restart_refuses_endpoint_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process-only destination cannot become restart replay authority."""

    target = "http://127.0.0.1:9099/v1"
    configured = "http://127.0.0.1:8000/v1"
    initial = ConsoleSessionSettings(
        provider="vllm",
        model="local-model",
        base_url=configured,
        streaming=False,
    )
    db, store, controller, _old_gateway = _controller(
        tmp_path,
        initial_settings=initial,
    )
    store.adopt_session_ephemeral_endpoint(
        "session-1",
        settings=initial,
        policy=ConsoleEphemeralEndpointPolicy(
            provider="vllm",
            model="local-model",
            base_url=target,
        ),
    )
    adapter_calls = 0

    def adapter(**_kwargs: object) -> dict[str, object]:
        nonlocal adapter_calls
        adapter_calls += 1
        return {"choices": [{"message": {"content": "unsettled"}}]}

    gateway = ConsoleProviderGateway(chat_api_call_fn=adapter)

    async def resolve_live(selection):
        resolution = ConsoleProviderResolution(
            provider="vllm",
            base_url=selection.base_url,
            model="local-model",
            ready=True,
            execution_key="vllm",
            endpoint_provenance=selection.endpoint_provenance,
            streaming=False,
        )
        return replace(
            resolution,
            resolved_destination=resolve_console_destination(resolution),
        )

    gateway.resolve_for_send = resolve_live
    controller.provider_gateway = gateway
    monkeypatch.setattr(store, "settle_dispatch_recovery", lambda *_a, **_k: False)

    first = await controller.submit_draft("crash boundary", session_id="session-1")

    assert first.provider_started is True
    assert adapter_calls == 1
    conversation_id = str(
        db.get_connection().execute("SELECT id FROM conversations").fetchone()[0]
    )
    row = (
        db.get_connection()
        .execute(
            "SELECT frozen_authority_json, resolved_destination_json "
            "FROM console_dispatch_checkpoints"
        )
        .fetchone()
    )
    assert row is not None
    assert target not in str(tuple(row))

    restarted, restarted_session_id = _restored_store(db, conversation_id)
    restarted.replace_session_settings(restarted_session_id, initial)
    recovery = restarted.dispatch_recovery_for_session(restarted_session_id)
    assert recovery is not None and recovery.checkpoint is not None
    assert (
        recovery.checkpoint.resolved_destination.endpoint_identity
        == EPHEMERAL_SESSION_ENDPOINT_OMITTED
    )
    assert (
        recovery.checkpoint.resolved_destination.endpoint_provenance
        is ConsoleEndpointProvenance.EPHEMERAL_SESSION
    )
    assert restarted.dispatch_recovery_blocks_submission(restarted_session_id) is True

    replay_calls = 0

    def replay_adapter(**_kwargs: object) -> dict[str, object]:
        nonlocal replay_calls
        replay_calls += 1
        return {"choices": [{"message": {"content": "must not run"}}]}

    replay_gateway = ConsoleProviderGateway(chat_api_call_fn=replay_adapter)

    async def resolve_configured(_selection):
        resolution = ConsoleProviderResolution(
            provider="vllm",
            base_url=configured,
            model="local-model",
            ready=True,
            execution_key="vllm",
            streaming=False,
        )
        return replace(
            resolution,
            resolved_destination=resolve_console_destination(resolution),
        )

    replay_gateway.resolve_for_send = resolve_configured
    restarted_controller = ConsoleChatController(
        store=restarted,
        provider_gateway=replay_gateway,
        provider="vllm",
        model="local-model",
    )

    retried = await restarted_controller.retry_dispatch_recovery(restarted_session_id)

    assert retried.accepted is False
    assert "destination" in retried.visible_copy.lower()
    assert replay_calls == 0


def _fail_trace_request_once(
    failure_kind: str,
    *,
    store: ConsoleChatStore,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[], None]:
    persistence = store.persistence
    assert persistence is not None
    repository = persistence.console_trace_repository
    assert repository is not None
    if failure_kind == "missing_repository":
        service_type = type(persistence)
        repository_property = service_type.console_trace_repository
        missing = True

        def restore() -> None:
            nonlocal missing
            missing = False

        monkeypatch.setattr(
            service_type,
            "console_trace_repository",
            property(
                lambda owner: (
                    None
                    if missing and owner is persistence
                    else repository_property.__get__(owner, service_type)
                )
            ),
        )
        return restore
    if failure_kind == "admission":
        original_ensure = repository.ensure_policy
        failed = False

        def fail_once(*args: Any, **kwargs: Any):
            nonlocal failed
            if not failed:
                failed = True
                raise RuntimeError("PRIVATE-TRACE-ADMISSION-FAILURE")
            return original_ensure(*args, **kwargs)

        monkeypatch.setattr(repository, "ensure_policy", fail_once)
        return lambda: None
    if failure_kind == "build":
        original_build = controller_module.build_console_request_for_preparation
        failed = False

        def fail_once(*args: Any, **kwargs: Any):
            nonlocal failed
            if not failed:
                failed = True
                raise TraceProvenancePersistenceError()
            return original_build(*args, **kwargs)

        monkeypatch.setattr(
            controller_module,
            "build_console_request_for_preparation",
            fail_once,
        )
        return lambda: None
    raise AssertionError(f"unknown failure kind: {failure_kind}")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ("missing_repository", "admission", "build"))
async def test_postcommit_trace_provenance_failure_pauses_and_retry_reuses_frozen_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    restore_failure = _fail_trace_request_once(
        failure_kind, store=store, monkeypatch=monkeypatch
    )

    first = await controller.submit_draft("secret durable body", session_id="session-1")

    paused = store.preparation_for_session("session-1")
    assert first.accepted is True
    assert first.provider_started is False
    assert paused is not None
    assert paused.state is ConsoleTurnPreparationState.PAUSED
    assert paused.pause_kind is ConsolePreparationPauseKind.TRACE_PROVENANCE
    assert preparation_actions(paused) == ("retry", "send_without_capture", "cancel")
    continuation = controller._durable_postcommit_continuations[paused.preparation_id]
    frozen_fingerprint = continuation.fingerprint
    frozen_messages = tuple(dict(row) for row in continuation.provider_messages)
    assert entries == []
    assert (
        db.get_connection().execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 2
    )
    checkpoint = (
        db.get_connection()
        .execute("SELECT * FROM console_dispatch_checkpoints")
        .fetchone()
    )
    assert checkpoint is not None
    assert "secret durable body" not in repr(dict(checkpoint))

    restore_failure()
    retried = await controller.retry_library_preparation(paused.preparation_id)

    assert retried.accepted is True
    assert len(entries) == 1
    assert entries[0]["capture_mode_override"] is ConsoleTraceCaptureMode.CAPTURE_ON
    assert entries[0]["trace_request"] is not None
    assert continuation.fingerprint == frozen_fingerprint
    assert tuple(dict(row) for row in continuation.provider_messages) == frozen_messages


@pytest.mark.asyncio
async def test_postcommit_trace_provenance_pause_can_resume_one_shot_capture_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    _fail_trace_request_once("missing_repository", store=store, monkeypatch=monkeypatch)

    first = await controller.submit_draft("secret durable body", session_id="session-1")
    paused = store.preparation_for_session("session-1")
    assert first.accepted is True
    assert paused is not None
    assert paused.pause_kind is ConsolePreparationPauseKind.TRACE_PROVENANCE
    assert entries == []

    resumed = await controller.send_without_capture(paused.preparation_id)

    assert resumed.accepted is True
    assert len(entries) == 1
    assert entries[0]["capture_mode_override"] is ConsoleTraceCaptureMode.CAPTURE_OFF
    assert entries[0]["trace_request"] is None


@pytest.mark.asyncio
async def test_postcommit_trace_provenance_cancel_retires_all_durable_owners(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    restore_failure = _fail_trace_request_once(
        "missing_repository", store=store, monkeypatch=monkeypatch
    )

    first = await controller.submit_draft("secret durable body", session_id="session-1")
    paused = store.preparation_for_session("session-1")
    assert paused is not None
    continuation = controller._durable_postcommit_continuations[paused.preparation_id]
    fingerprint = continuation.fingerprint
    cancelled = controller.cancel_library_preparation(paused.preparation_id)
    repeated = controller.cancel_library_preparation(paused.preparation_id)

    assert first.provider_started is False
    assert cancelled.visible_copy == "Trace recovery canceled."
    assert repeated.accepted is False
    assert entries == []
    assert store.preparation_for_session("session-1") is None
    assert paused.preparation_id not in controller._durable_postcommit_continuations
    assert store.durable_acceptance_retired(paused.preparation_id, fingerprint)
    assert (
        db.get_connection()
        .execute("SELECT COUNT(*) FROM console_dispatch_checkpoints")
        .fetchone()[0]
        == 0
    )
    assert db.get_message_by_id(first.user_message_id) is None
    assert db.get_message_by_id(first.assistant_message_id) is None
    restarted = ConsoleChatStore(persistence=ChatPersistenceService(db))
    assert restarted.dispatch_recovery_for_session("session-1") is None
    # TASK-49213: the accepted send saved this chat, so the next one stays in it.
    saved_id = continuation.commit.identity.conversation_id
    assert store.sessions()[0].persisted_conversation_id == saved_id
    restore_failure()
    second = await controller.submit_draft("next body", session_id="session-1")
    assert second.accepted is True, second.visible_copy
    rows = db.get_connection().execute("SELECT id FROM conversations").fetchall()
    assert [row[0] for row in rows] == [saved_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "library_error, settings_saved",
    [(None, True), (RuntimeError("policy"), True), (asyncio.CancelledError(), False)],
    ids=["saved", "library-save-fails", "task-cancelled"],
)
async def test_cancel_saves_edits_made_while_the_trace_card_was_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    library_error: BaseException | None,
    settings_saved: bool,
) -> None:
    """Edits staged before the session learned it was saved outlive Cancel.

    A failed Library save must not cost the settings; a cancelled task just stops.
    """
    db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    _fail_trace_request_once("missing_repository", store=store, monkeypatch=monkeypatch)
    await controller.submit_draft("secret durable body", session_id="session-1")
    paused = store.preparation_for_session("session-1")
    assert paused is not None

    settings = ConsoleSessionSettings(
        provider="llama_cpp", model="test-model", temperature=0.33, streaming=False
    )
    commit = store.commit_console_settings_live(
        ConsoleSettingsSubmission(
            submission_id="while-paused",
            action=ConsoleSettingsAction.APPLY_TO_CHAT,
            surface=ConsoleSettingsSurface.FULL_SETTINGS,
            origin=store.capture_console_settings_origin("session-1"),
            draft=ConsoleSettingsDraftState(
                settings=settings,
                context_policy_overrides=ConsoleContextPolicyOverrides(),
                field_drafts=(),
                model_drafts=(),
                endpoint_draft=None,
            ),
            user_display_name_override=None,
            default_field_mask=frozenset(),
        )
    )
    await store.persist_console_settings_commit_serialized(commit)
    before = store.session_library_policy_candidate("session-1")
    edited = ConsoleLibraryPolicyCandidate(
        before.auto_retrieve,
        ConsoleAssistantLibraryAccess.BLOCKED
        if before.assistant_access is ConsoleAssistantLibraryAccess.ALLOWED
        else ConsoleAssistantLibraryAccess.ALLOWED,
    )
    store.stage_session_library_policy("session-1", edited)

    if library_error is not None:
        monkeypatch.setattr(
            store, "save_session_library_policy", AsyncMock(side_effect=library_error)
        )
    controller.cancel_library_preparation(paused.preparation_id)
    assert store.session_library_policy_candidate("session-1") == edited
    (outcome,) = await asyncio.gather(
        *controller._maintenance_background, return_exceptions=True
    )
    assert type(outcome) is type(library_error)

    saved_id = store.sessions()[0].persisted_conversation_id
    service = ChatPersistenceService(db)
    durable = service.get_conversation_generation_settings(saved_id)
    temperature = durable.snapshot and durable.snapshot.temperature
    assert (temperature == 0.33) is settings_saved
    if library_error is not None:
        return
    policy = service.console_library_policy_repository.read(saved_id).durable_policy
    assert policy.assistant_access is edited.assistant_access


@pytest.mark.asyncio
async def test_postcommit_trace_provenance_failure_terminates_autonomous_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)
    entries = _record_provider_entries(controller, monkeypatch)
    _fail_trace_request_once("missing_repository", store=store, monkeypatch=monkeypatch)
    coordinator = controller.prompt_queue_coordinator
    registry = coordinator.registry
    begun = registry.begin_chain("session-1", context_epoch=0, expected_revision=0)
    admitted = registry.admit(
        "session-1",
        text="autonomous queued body",
        expected_revision=begun.snapshot.revision,
    )
    assert admitted.entry_id is not None
    coordinator._chains["session-1"] = _PromptChain()
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED), session_id="session-1"
    )
    submitted: list[ConsoleSubmitResult] = []

    async def submit_queued(text: str, **kwargs: Any):
        result = await controller.submit_draft(
            text,
            session_id=kwargs["session_id"],
            origin=ConsoleSubmissionOrigin.QUEUED,
            queue_entry_id=kwargs["entry_id"],
            queue_authorization=kwargs["authorization"],
        )
        submitted.append(result)
        return result

    coordinator._submit_queued = submit_queued
    await coordinator._drain_waiting("session-1", ConsoleRunStatus.COMPLETED)

    assert len(submitted) == 1
    assert submitted[0].accepted is True
    assert submitted[0].provider_started is False
    assert submitted[0].terminal_status is ConsoleRunStatus.FAILED
    assert entries == []
    assert store.preparation_for_session("session-1") is None
    assert controller.trace_call_recovery_preparation() is None
    assert controller._durable_postcommit_continuations == {}
    assert "session-1" not in coordinator._chains
    assert registry.snapshot("session-1").total_count == 0
