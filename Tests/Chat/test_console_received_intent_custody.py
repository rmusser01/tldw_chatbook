"""Early received input custody without premature clearing or transfer.

These controls verify admission and scheduling. Actual native producer retirement
and natural Preparing/input frames are covered by separate integration controls.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
import pytest_asyncio

from Tests.Chat.test_console_automatic_library_preparation import _preparation
from Tests.Chat.test_console_received_custody import (
    _attachment,
    _retire,
)
from Tests.Chat.test_console_received_custody import (
    _case as complete_case,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_configuration_preparation import (
    ConsoleTurnCaptureSelection,
)
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ConsoleTurnPreparationState,
)
from Tests.Chat.console_controller_factory import bind_runtime_app

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest_asyncio.fixture
async def intent_case():
    runtime, store, session, request = complete_case()
    controller = ConsoleChatController(store=store, provider_gateway=SimpleNamespace())
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    store.set_session_draft(session.id, request.draft)
    try:
        yield runtime, store, session, request
    finally:
        await _retire(runtime)


def _intent(case, *, turn_id="received-unconfigured", queue_revision=None):
    from tldw_chatbook.Chat.console_received_intent import ConsoleReceivedTurnIntent

    runtime, store, session, request = case
    launch, revision, _notice = runtime.snapshot_console_staged_evidence()
    return ConsoleReceivedTurnIntent(
        turn_id=turn_id,
        session_id=session.id,
        inputs=store.session_input_snapshot(session.id),
        selection=ConsoleTurnCaptureSelection(
            provider_selection=request.configuration.provider_selection,
            presentation_context=request.configuration.presentation_context,
            rag_defaults={},
            tool_configuration={"agent_runtime_enabled": False},
            skill_workspace_id=None,
            project_bindings_eligible=False,
            agent_runtime_enabled=False,
        ),
        staged_evidence_launch=launch,
        staged_evidence_revision=revision,
        view_attachment_generation=runtime._attached_generation or 0,
        queue_revision=queue_revision,
    )


async def test_normal_receipt_precedes_lazy_driver_without_moving_staged_inputs(
    intent_case,
):
    runtime, store, session, request = intent_case
    attachment = _attachment("received-original-attachment")
    assert store.add_pending_attachment(session.id, attachment)
    intent = _intent(intent_case)
    before_prefill = store.session_one_shot_prefill_snapshot(session.id)

    turn_id = runtime.accept_received_intent(intent)

    claim = store.received_turn_for_session(session.id)
    record = runtime._turn_custody[turn_id]
    assert turn_id == intent.turn_id and claim.request_id == turn_id
    assert record.received_claim is claim and record.store is store
    assert record.request is None
    assert record.received_intent is intent
    assert record.task is not None and not record.task.done()
    assert runtime._chat_controller.activity_for(session.id).preparing_before_acceptance
    assert store.preparation_for_session(session.id) is None
    assert store.session_draft(session.id) == request.draft
    assert store.pending_attachments(session.id) == [attachment]
    assert store.pending_attachments(session.id)[0] is attachment
    assert record.inputs.attachments == ()
    assert store.session_one_shot_prefill_snapshot(session.id) == before_prefill

    # No task step occurs before cancellation. Receipt cancellation must retain
    # all still-live input and retire the exact occupied admission slot.
    record.task.cancel()
    await asyncio.gather(record.task, return_exceptions=True)
    await asyncio.sleep(0)
    assert store.received_turn_for_session(session.id) is None
    assert not runtime.has_custodied_turns(session.id)
    assert store.session_draft(session.id) == request.draft
    assert store.pending_attachments(session.id)[0] is attachment


async def test_duplicate_receipt_preserves_later_draft_and_attachment(intent_case):
    runtime, store, session, _request = intent_case
    original = _attachment("received-first-attachment")
    later = _attachment("received-later-attachment")
    assert store.add_pending_attachment(session.id, original)
    first = _intent(intent_case)
    first_id = runtime.accept_received_intent(first)
    claim = store.received_turn_for_session(session.id)
    first_task = runtime._turn_custody[first_id].task
    assert store.add_pending_attachment(session.id, later)
    store.set_session_draft(session.id, "newer authored draft")
    second = _intent(intent_case, turn_id="received-loser")

    with pytest.raises(RuntimeError):
        runtime.accept_received_intent(second)

    assert tuple(runtime._turn_custody) == (first_id,)
    assert store.received_turn_for_session(session.id) is claim
    assert store.session_draft(session.id) == second.inputs.draft
    assert store.pending_attachments(session.id) == [original, later]
    assert store.pending_attachments(session.id)[0] is original
    assert store.pending_attachments(session.id)[1] is later
    first_task.cancel()
    await asyncio.gather(first_task, return_exceptions=True)
    await asyncio.sleep(0)
    assert store.received_turn_for_session(session.id) is None
    assert store.session_draft(session.id) == second.inputs.draft
    assert store.pending_attachments(session.id) == [original, later]


async def test_received_scheduling_failure_releases_claim_and_keeps_staging(
    intent_case,
    monkeypatch,
):
    runtime, store, session, request = intent_case
    attachment = _attachment("received-scheduling-attachment")
    assert store.add_pending_attachment(session.id, attachment)
    intent = _intent(intent_case)
    before_prefill = store.session_one_shot_prefill_snapshot(session.id)

    def fail_to_schedule(_coroutine):
        raise RuntimeError("received injected scheduling failure")

    monkeypatch.setattr(runtime, "_create_custody_task", fail_to_schedule)
    with pytest.raises(RuntimeError, match="received injected scheduling failure"):
        runtime.accept_received_intent(intent)

    assert store.received_turn_for_session(session.id) is None
    assert not runtime.has_custodied_turns(session.id)
    assert store.session_draft(session.id) == request.draft
    assert store.pending_attachments(session.id) == [attachment]
    assert store.pending_attachments(session.id)[0] is attachment
    assert store.session_one_shot_prefill_snapshot(session.id) == before_prefill


async def test_command_claim_has_no_desktop_draft_transfer(intent_case):
    from dataclasses import replace

    runtime, store, session, _request = intent_case
    intent = replace(
        _intent(intent_case),
        inputs=store.command_input_snapshot(
            session.id, text="phone", command_id="phone-a"
        ),
    )
    runtime.accept_received_intent(intent)
    claim = store.received_turn_for_session(session.id)
    assert claim.draft_revision is None
    assert store.session_draft(session.id) == "captured original draft"
    record = runtime._turn_custody[intent.turn_id]
    assert record.request is None and not record.inputs.durable_accepted


@pytest.mark.parametrize("failure", ("scheduling", "configuration"))
async def test_received_early_failure_releases_exact_native_user_proof(
    intent_case, monkeypatch, failure
):
    from dataclasses import replace

    runtime, store, session, _request = intent_case
    recovery = runtime.ensure_archive_recovery()
    proof = recovery.issue_user_proof(session.id)
    intent = replace(_intent(intent_case), recovery_user_origin=proof)
    assert recovery._proofs[id(proof)] is proof
    if failure == "scheduling":

        def refuse(_coroutine):
            raise RuntimeError("native received scheduling refused")

        monkeypatch.setattr(runtime, "_create_custody_task", refuse)
        with pytest.raises(RuntimeError, match="native received scheduling refused"):
            runtime.accept_received_intent(intent)
    else:
        turn_id = runtime.accept_received_intent(intent)
        task = runtime._turn_custody[turn_id].task
        session.settings_revision += 1
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)
    assert not runtime.has_custodied_turns(session.id)
    assert store.received_turn_for_session(session.id) is None
    assert id(proof) not in recovery._proofs
    assert id(proof) not in recovery._accepted_proofs


def _pause(case, kind, *, input_draft_revision=None):
    """Leave a paused send holding the conversation's admission slot."""
    _runtime, store, session, _request = case
    paused = _preparation(
        session_id=session.id,
        state=ConsoleTurnPreparationState.PAUSED,
        pause_kind=kind,
    )
    paused = replace(paused, input_draft_revision=input_draft_revision)
    store._preparations_by_session[session.id] = paused
    store._preparations_by_id[paused.preparation_id] = paused


@pytest.mark.parametrize(
    "kind",
    [
        ConsolePreparationPauseKind.TRACE_CALL,
        ConsolePreparationPauseKind.TRACE_PROVENANCE,
    ],
)
async def test_a_send_behind_a_trace_card_moves_to_the_shelf_once(intent_case, kind):
    """TASK-33621.56: the message and its attachment leave the composer together,
    Restore gives both back, and a second message is never hidden behind it."""
    from tldw_chatbook.Chat.console_unsent_turn import ConsoleLastSendBlockedError

    runtime, store, session, request = intent_case
    attachment = _attachment("sent-behind-a-paused-send")
    assert store.add_pending_attachment(session.id, attachment)
    _pause(intent_case, kind)

    with pytest.raises(ConsoleLastSendBlockedError, match="Last send is blocked"):
        runtime.accept_received_intent(_intent(intent_case))

    (entry,) = runtime.recoveries_for_session(session.id)
    assert entry.draft == request.draft and entry.attachments == (attachment,)
    assert entry.reason == "Last send is blocked; resolve it first."
    assert store.session_draft(session.id) == ""
    assert store.pending_attachments(session.id) == []

    store.set_session_draft(session.id, "a third message")
    with pytest.raises(ConsoleLastSendBlockedError):
        runtime.accept_received_intent(_intent(intent_case, turn_id="third"))
    assert runtime.recoveries_for_session(session.id) == (entry,)
    assert store.session_draft(session.id) == "a third message"

    with pytest.raises(RuntimeError, match="Send or clear the text"):
        runtime.restore_turn_recovery(entry.turn_id)
    assert runtime.recoveries_for_session(session.id) == (entry,)

    store.set_session_draft(session.id, "")
    runtime.restore_turn_recovery(entry.turn_id)
    assert store.session_draft(session.id) == request.draft
    assert store.pending_attachments(session.id) == [attachment]
    assert runtime.recoveries_for_session(session.id) == ()


@pytest.mark.parametrize(
    "kind",
    [
        kind
        for kind in ConsolePreparationPauseKind
        if kind
        not in {
            ConsolePreparationPauseKind.TRACE_CALL,
            ConsolePreparationPauseKind.TRACE_PROVENANCE,
        }
    ],
)
async def test_a_send_behind_any_other_pause_stays_in_the_composer(intent_case, kind):
    """TASK-33621.56: there the composer may still show the paused send's own
    text, so shelving it would offer that message a second time."""
    from tldw_chatbook.Chat.console_unsent_turn import ConsoleLastSendBlockedError

    runtime, store, session, request = intent_case
    _pause(intent_case, kind)

    with pytest.raises(ConsoleLastSendBlockedError):
        runtime.accept_received_intent(_intent(intent_case))

    assert runtime.recoveries_for_session(session.id) == ()
    assert store.session_draft(session.id) == request.draft


async def test_a_blocked_sends_own_retained_text_is_never_shelved(intent_case):
    """Review: a Stop during the save leaves the message in the composer behind
    the trace card. Shelved, it was offered again after the card sent it."""
    from tldw_chatbook.Chat.console_unsent_turn import ConsoleLastSendBlockedError

    runtime, store, session, request = intent_case
    _pause(
        intent_case,
        ConsolePreparationPauseKind.TRACE_PROVENANCE,
        input_draft_revision=store.session_input_snapshot(session.id).draft_revision,
    )

    with pytest.raises(ConsoleLastSendBlockedError):
        runtime.accept_received_intent(_intent(intent_case))

    assert runtime.recoveries_for_session(session.id) == ()
    assert store.session_draft(session.id) == request.draft


async def test_an_image_only_send_is_shelved_and_discard_keeps_the_card(intent_case):
    """TASK-33621.56: Discard drops the message, never the send the card holds."""
    from tldw_chatbook.Chat.console_unsent_turn import ConsoleLastSendBlockedError

    runtime, store, session, _request = intent_case
    store.set_session_draft(session.id, "")
    attachment = _attachment("image-only")
    assert store.add_pending_attachment(session.id, attachment)
    _pause(intent_case, ConsolePreparationPauseKind.TRACE_PROVENANCE)
    paused = store.preparation_for_session(session.id)

    with pytest.raises(ConsoleLastSendBlockedError):
        runtime.accept_received_intent(_intent(intent_case))

    (entry,) = runtime.recoveries_for_session(session.id)
    assert (entry.draft, entry.attachments) == ("", (attachment,))
    assert runtime.discard_turn_recovery(entry.turn_id)
    assert runtime.recoveries_for_session(session.id) == ()
    assert store.preparation_for_session(session.id) is paused


async def test_a_draft_edited_since_the_press_is_not_shelved(intent_case):
    """TASK-33621.56: nothing typed after the press may be lost or split."""
    from tldw_chatbook.Chat.console_unsent_turn import ConsoleLastSendBlockedError

    runtime, store, session, _request = intent_case
    attachment = _attachment("still-staged")
    assert store.add_pending_attachment(session.id, attachment)
    staged = store.session_input_snapshot(session.id).attachment_revision
    _pause(intent_case, ConsolePreparationPauseKind.TRACE_PROVENANCE)
    intent = _intent(intent_case)
    intent = replace(intent, _pressed_inputs=intent.inputs)
    store.set_session_draft(session.id, "edited after the press")

    with pytest.raises(ConsoleLastSendBlockedError):
        runtime.accept_received_intent(intent)

    assert runtime.recoveries_for_session(session.id) == ()
    assert store.session_draft(session.id) == "edited after the press"
    assert store.pending_attachments(session.id) == [attachment]
    assert store.session_input_snapshot(session.id).attachment_revision == staged


async def test_the_ordinary_route_says_the_last_send_is_blocked_too(intent_case):
    """TASK-33621.56: its raw text was "... already has an admission owner."."""
    from tldw_chatbook.Chat.console_unsent_turn import ConsoleLastSendBlockedError

    runtime, store, session, request = intent_case
    _pause(intent_case, ConsolePreparationPauseKind.RETRIEVAL)

    with pytest.raises(ConsoleLastSendBlockedError):
        runtime.accept_turn(request)
    assert store.session_draft(session.id) == request.draft
