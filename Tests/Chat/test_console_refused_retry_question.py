"""TASK-64937: a Retry never sends a request that leaves its question out.

A refused send is taken back with its question. When the question cannot be
removed (a locked database), the send goes back to its card. The question was
already marked as failed then, and a failed question is not part of a request:
the next Retry was accepted and sent without it.

The tests of a question that *is* removed pass without this fix too, and so do
those of a stopped queued send and of a first send. They pin what
``test_console_unsettled_send_exits.py`` (TASK-58147) leaves out.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_automatic_library_preparation import (
    ConsoleChatController,
    ConsoleChatStore,
    _BlockingFirstFence,
    _DestinationSequenceFence,
    _paused_queued_send,
    _PolicyCoordinator,
    _RagService,
    _until_provider_starts,
)
from tldw_chatbook import emergency_stop
from tldw_chatbook.Agents.execution_capacity import CapacityRefused
from tldw_chatbook.Chat import console_ordinary_tree
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_library_policy import ConsoleAutoRetrieve
from tldw_chatbook.Chat.console_prompt_mixins import MixinSourceChangedError
from tldw_chatbook.Chat.console_prompt_queue_coordinator import (
    CONTEXT_CHANGED_REVIEW_NOTICE,
)
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ConsoleTurnPreparationState,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]

HERE, ELSEWHERE = "http://127.0.0.1:9099", "http://127.0.0.1:9199"
HELD = "Emergency stop is active"


def _set_stop() -> None:
    emergency_stop.set_emergency_stop(
        emergency_stop.default_emergency_stop_path(), reason="landed on a resumed send"
    )


def _clear_stop() -> None:
    emergency_stop.clear_emergency_stop(emergency_stop.default_emergency_stop_path())


def _assert_destination_pause(store, session_id):
    paused = store.preparation_for_session(session_id)
    assert paused.state is ConsoleTurnPreparationState.PAUSED
    assert paused.pause_kind is ConsolePreparationPauseKind.DESTINATION_CHANGED
    return paused


async def _paused_on_destination(store, *, pause="destination"):
    """A send whose first retry found another destination, or did not run yet."""
    store.library_policy_coordinator = _PolicyCoordinator(ConsoleAutoRetrieve.AUTOMATIC)
    gateway = _DestinationSequenceFence((HERE, ELSEWHERE, HERE, HERE))
    service = _RagService(error=RuntimeError("search failed"))
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    bind_app(controller, SimpleNamespace(library_rag_search_service=service))
    first = await controller.submit_draft("held question")
    service.error = None
    if pause == "search":
        gateway.endpoints[:] = [HERE] * 3
        return controller, gateway, store.preparation_for_session(first.session_id)
    await controller.retry_library_preparation(first.preparation_id)
    return controller, gateway, _assert_destination_pause(store, first.session_id)


def _refuse(monkeypatch, controller, refusal: str) -> None:
    """Make the next send stop at one point before its acceptance."""

    async def fails(*_args, **_kwargs):
        raise RuntimeError("not available")

    if refusal == "stop":
        _set_stop()
    elif refusal == "hook input":
        monkeypatch.setattr(controller, "_submission_hook_input", fails)
    elif refusal == "blocked by hook":

        async def blocked(*_args, **_kwargs):
            return SimpleNamespace(blocked=True, reason="no", context="")

        monkeypatch.setattr(controller, "_legacy_submission_hook_input", blocked)
    elif refusal == "skill":

        async def refuse(messages, *_args, **_kwargs):
            return messages, "skill refused", (), (), None

        monkeypatch.setattr(controller, "_apply_skill_substitution", refuse)
    elif refusal == "assembly fails":
        monkeypatch.setattr(controller, "_apply_chat_dictionaries", fails)
    else:

        async def busy(*_args, **_kwargs):
            raise CapacityRefused("busy")

        monkeypatch.setattr(console_ordinary_tree, "admit_ordinary_turn", busy)


def _notices(store, session_id):
    return [
        row.content
        for row in store.messages_for_session(session_id)
        if row.role is ConsoleMessageRole.SYSTEM
    ]


@pytest.mark.parametrize(
    ("refusal", "notice"),
    [
        ("blocked by hook", "Send blocked by hook: no"),
        ("skill", "skill refused"),
        ("assembly fails", None),
    ],
)
async def test_a_refused_resumed_send_lets_the_next_send_through(
    monkeypatch, refusal, notice
):
    store = ConsoleChatStore()
    controller, gateway, paused = await _paused_on_destination(store)

    with monkeypatch.context() as patch:
        _refuse(patch, controller, refusal)
        refused = await controller.retry_library_preparation(paused.preparation_id)

    assert not refused.accepted and gateway.provider_calls == 0
    assert store.preparation_for_session(paused.session_id) is None
    assert store.session_draft(paused.session_id) == "held question"
    if notice is not None:
        # Written below the question, it would go with it.
        assert _notices(store, paused.session_id)[-1].startswith(notice)
    if refusal == "assembly fails":
        return  # In the app the turn's hook scope ends its run state; none here.
    result = await controller.submit_draft("next question")
    assert result.accepted, result.visible_copy
    assert [m["content"] for m in gateway.messages if m["role"] == "user"] == [
        "next question"
    ]


async def test_a_resumed_send_refused_by_a_busy_workspace_keeps_its_card(monkeypatch):
    store = ConsoleChatStore()
    controller, gateway, paused = await _paused_on_destination(store)

    with monkeypatch.context() as patch:
        _refuse(patch, controller, "no capacity")
        refused = await controller.retry_library_preparation(paused.preparation_id)

    assert not refused.accepted and gateway.provider_calls == 0
    kept = store.preparation_for_session(paused.session_id)
    assert kept.state is ConsoleTurnPreparationState.PAUSED
    result = await controller.retry_library_preparation(paused.preparation_id)
    assert result.accepted, result.visible_copy
    assert gateway.messages[-1]["content"] == "held question"


class _ElsewhereOnce(_BlockingFirstFence):
    """The queued send finds another destination on its first retry."""

    async def resolve_for_send(self, selection):
        resolution = await super().resolve_for_send(selection)
        if self.resolve_calls != 3:
            return resolution
        return replace(
            resolution,
            base_url=ELSEWHERE,
            resolved_destination=replace(
                resolution.resolved_destination, endpoint_identity=ELSEWHERE
            ),
        )


@pytest.mark.parametrize("pause", ["search", "destination"])
async def test_a_queued_send_refused_by_a_stop_on_its_retry_goes_out_later(pause):
    """The refused entry goes back to its queue, whichever pause it left."""
    gateway = _BlockingFirstFence() if pause == "search" else _ElsewhereOnce()
    controller, store, _, service, paused, first, second = await _paused_queued_send(
        gateway=gateway
    )
    session_id = paused.session_id
    service.error = None
    if pause == "destination":
        await controller.retry_library_preparation(paused.preparation_id)
        _assert_destination_pause(store, session_id)
    _set_stop()

    refused = await controller.retry_library_preparation(paused.preparation_id)

    assert not refused.accepted and refused.visible_copy.startswith(HELD)
    assert store.preparation_for_session(session_id) is None
    queue = controller.prompt_queue_registry.snapshot(session_id)
    assert [entry.entry_id for entry in queue.entries] == [
        first.entry_id,
        second.entry_id,
    ]
    assert [
        row.content
        for row in store.messages_for_session(session_id)
        if row.role is ConsoleMessageRole.USER
    ] == ["owner"]
    assert _notices(store, session_id)[-1].startswith(HELD)

    _clear_stop()
    coordinator = controller.prompt_queue_coordinator
    # The refused echo's removal changed the chat, so the queue asks for a review.
    review = await coordinator.resume_and_drain(session_id)
    assert review.detail == CONTEXT_CHANGED_REVIEW_NOTICE
    await coordinator.use_current_context_and_resume(
        session_id,
        expected_revision=review.snapshot.revision,
        reviewed_context_epoch=store.conversation_context_epoch(session_id),
    )

    assert gateway.provider_calls == 3
    assert controller.prompt_queue_registry.snapshot(session_id).total_count == 0


def _locked(*_args, **_kwargs):
    raise RuntimeError("database is locked")


@pytest.mark.parametrize("pause", ["search", "destination"])
@pytest.mark.parametrize(
    "refusal", ["stop", "hook input", "blocked by hook", "skill", "assembly fails"]
)
async def test_a_retry_sends_the_question_that_could_not_be_removed(
    monkeypatch, tmp_path, owned_console_databases, refusal, pause
):
    db = CharactersRAGDB(tmp_path / "locked.sqlite", client_id="task-64937")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    controller, gateway, paused = await _paused_on_destination(store, pause=pause)
    owned_console_databases(db, controller)

    with monkeypatch.context() as patch:
        _refuse(patch, controller, refusal)
        patch.setattr(store, "delete_message", _locked)
        refused = await controller.retry_library_preparation(paused.preparation_id)
    _clear_stop()

    assert not refused.accepted and gateway.provider_calls == 0
    kept = store.preparation_for_session(paused.session_id)
    assert kept.state is ConsoleTurnPreparationState.PAUSED
    result = await controller.retry_library_preparation(paused.preparation_id)
    assert result.accepted, result.visible_copy
    assert [m["content"] for m in gateway.messages if m["role"] == "user"] == [
        "held question"
    ]


async def test_a_first_send_whose_question_cannot_be_removed_is_marked_unsent(
    monkeypatch, tmp_path, owned_console_databases
):
    """It has no card to go back to, so nothing else would say it was not sent."""
    db = CharactersRAGDB(tmp_path / "first.sqlite", client_id="task-64937")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    store.library_policy_coordinator = _PolicyCoordinator(ConsoleAutoRetrieve.NEVER)
    gateway = _DestinationSequenceFence((HERE,))
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    bind_app(controller, SimpleNamespace())
    owned_console_databases(db, controller)

    with monkeypatch.context() as patch:
        _refuse(patch, controller, "hook input")
        patch.setattr(store, "delete_message", _locked)
        refused = await controller.submit_draft("first question")

    [question] = [
        row
        for row in store.messages_for_session(store.active_session_id)
        if row.role is ConsoleMessageRole.USER
    ]
    assert not refused.accepted and refused.visible_copy == "Required hook input failed."
    assert question.status == "failed" and gateway.provider_calls == 0


@pytest.mark.parametrize("pause", ["search", "destination"])
@pytest.mark.parametrize("refusal", ["stop", "hook input", "skill"])
async def test_a_queued_retry_sends_the_question_that_could_not_be_removed(
    monkeypatch, refusal, pause
):
    gateway = _BlockingFirstFence() if pause == "search" else _ElsewhereOnce()
    controller, store, _, service, paused, first, second = await _paused_queued_send(
        gateway=gateway
    )
    session_id = paused.session_id
    service.error = None
    if pause == "destination":
        await controller.retry_library_preparation(paused.preparation_id)
        _assert_destination_pause(store, session_id)

    with monkeypatch.context() as patch:
        _refuse(patch, controller, refusal)
        patch.setattr(store, "delete_message", _locked)
        refused = await controller.retry_library_preparation(paused.preparation_id)
    _clear_stop()

    assert not refused.accepted
    kept = store.preparation_for_session(session_id)
    assert kept.state is ConsoleTurnPreparationState.PAUSED
    queue = controller.prompt_queue_registry.snapshot(session_id)
    assert [entry.entry_id for entry in queue.entries] == [
        first.entry_id,
        second.entry_id,
    ]
    sent, stream = [], gateway.stream_chat

    def recorded(resolution, messages, **kwargs):
        sent.append([m["content"] for m in messages if m["role"] == "user"][-1])
        return stream(resolution, messages, **kwargs)

    monkeypatch.setattr(gateway, "stream_chat", recorded)
    result = await controller.retry_library_preparation(paused.preparation_id)
    assert result.accepted, result.visible_copy
    assert sent[0] == "frozen queued"


@pytest.mark.parametrize("refusal", ["stop", "hook input"])
async def test_a_queued_first_send_whose_question_cannot_be_removed_goes_out_later(
    monkeypatch, refusal
):
    """TASK-68931: the entry goes back to its queue, and the chat is free."""
    store = ConsoleChatStore()
    store.library_policy_coordinator = _PolicyCoordinator(ConsoleAutoRetrieve.NEVER)
    session_id = store.create_session(session_id="session-1", ephemeral=True).id
    gateway = _BlockingFirstFence()
    controller = ConsoleChatController(store=store, provider_gateway=gateway)
    bind_app(controller, SimpleNamespace())
    sent, stream = [], gateway.stream_chat

    def recorded(resolution, messages, **kwargs):
        sent.append([m["content"] for m in messages if m["role"] == "user"])
        return stream(resolution, messages, **kwargs)

    monkeypatch.setattr(gateway, "stream_chat", recorded)
    chain = asyncio.create_task(controller.run_prompt_chain("owner", session_id=session_id))
    await _until_provider_starts(gateway.started, chain)
    revision = controller.prompt_queue_registry.snapshot(session_id).revision
    entry = await controller.queue_prompt(
        session_id, text="queued", expected_revision=revision
    )
    resolve = gateway.resolve_for_send

    async def stopped_inside_the_send(selection):
        _set_stop()  # any earlier, and the queue would not start the send
        return await resolve(selection)

    with monkeypatch.context() as patch:
        if refusal == "stop":
            patch.setattr(gateway, "resolve_for_send", stopped_inside_the_send)
        else:
            _refuse(patch, controller, refusal)
        patch.setattr(store, "delete_message", _locked)
        gateway.release.set()
        await chain
    _clear_stop()

    assert store.preparation_for_session(session_id) is None
    queue = controller.prompt_queue_registry.snapshot(session_id)
    assert [waiting.entry_id for waiting in queue.entries] == [entry.entry_id]
    echoes = [
        row
        for row in store.messages_for_session(session_id)
        if row.role is ConsoleMessageRole.USER and row.content == "queued"
    ]
    assert [row.status for row in echoes] == ["failed"]

    coordinator = controller.prompt_queue_coordinator
    resumed = await coordinator.resume_and_drain(session_id)
    if resumed.detail == CONTEXT_CHANGED_REVIEW_NOTICE:
        await coordinator.use_current_context_and_resume(
            session_id,
            expected_revision=resumed.snapshot.revision,
            reviewed_context_epoch=store.conversation_context_epoch(session_id),
        )
    assert sent == [["owner"], ["owner", "queued"]]
    assert controller.prompt_queue_registry.snapshot(session_id).total_count == 0


@pytest.mark.parametrize("pause", ["search", "destination"])
@pytest.mark.parametrize("refusing_check", [1, 2], ids=["card", "send"])
async def test_a_retry_refused_by_a_changed_mix_in_leaves_its_question_unmarked(
    monkeypatch, tmp_path, owned_console_databases, refusing_check, pause
):
    """The card checks the mix-ins before the send starts, the send once more."""
    db = CharactersRAGDB(tmp_path / "mixin.sqlite", client_id="task-64937")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    store.create_session(title="mix-ins")  # a chat's first send captures none
    controller, gateway, paused = await _paused_on_destination(store, pause=pause)
    owned_console_databases(db, controller)
    continuation = controller._prepared_send_continuations[paused.preparation_id]
    assert continuation.prompt_mixin_capture is not None
    mixins, witness, real_current = continuation.prompt_mixin_capture
    changed = False

    def current():
        if changed:
            raise MixinSourceChangedError("mixin_source_changed")
        real_current()

    current.revision = real_current.revision

    controller._prepared_send_continuations[paused.preparation_id] = replace(
        continuation, prompt_mixin_capture=(mixins, witness, current)
    )
    real = controller._refresh_native_continuation_identity
    calls = []

    async def changes_inside_the_send(*args, **kwargs):
        nonlocal changed
        calls.append(args)
        changed = len(calls) == refusing_check
        return await real(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(
            controller, "_refresh_native_continuation_identity", changes_inside_the_send
        )
        patch.setattr(store, "delete_message", _locked)
        with contextlib.suppress(RuntimeError):  # the locked database, for the card
            await controller.retry_library_preparation(paused.preparation_id)
    assert len(calls) == refusing_check and gateway.provider_calls == 0
    kept = store.preparation_for_session(paused.session_id)
    assert kept.state is ConsoleTurnPreparationState.PAUSED
    changed = False

    result = await controller.retry_library_preparation(paused.preparation_id)
    assert result.accepted, result.visible_copy
    assert [m["content"] for m in gateway.messages if m["role"] == "user"] == [
        "held question"
    ]
