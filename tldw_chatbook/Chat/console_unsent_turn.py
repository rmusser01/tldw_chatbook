"""Keep a paused send's two surfaces -- shelf and card -- from disagreeing.

TASK-33621.20. When an Automatic Library search times out, fails or is
stopped, the send pauses twice over: the store keeps a PAUSED preparation, and
the runtime keeps the unsent turn on the shelf with Restore and Discard. The
transcript card offers Retry / Send once without Library / Cancel for the same
send.

Shelf to card: Restore and Discard used to act on the runtime's copy only.
The paused preparation stayed, and the store refused every later send in the
conversation ("Last send is blocked; resolve it first.") -- after Discard,
after a policy switch to Never, for good. They now release the exact paused
preparation. Cancelling it writes the sent text back into the stored draft, so
the draft the shelf action left is put back.

Card to shelf (pre-merge review): while a card action sends the turn, the
shelf must not offer it -- Restore would send it twice, and Discard would not
stop it. Nor may the composer keep its text (TASK-33621.143). The card takes
that text out (and puts it back if the send stays unsent) and holds the turn
off the shelf for the action, keeps holding it if the send pauses again (the
card covers every re-pause), drops it once the send is accepted or Cancel has
put it back in the composer with its attachments, and offers it again
otherwise.

Card-owned pauses (TASK-33621.18): a capture pause has no shelf entry of its
own to offer -- only its card ends it. Its unsent turn is recorded already
held, and the card settles it the same way. So does a compaction hold's: once
its card's send is refused, that turn is all that is left of the message.

Sends behind a paused one (TASK-33621.56): the paused preparation holds the
conversation's one admission slot, so the next send is refused before it has a
turn. Behind a trace card, whose own message already left the composer, that
next message moves to the shelf; behind any other pause it stays in the
composer. Either way the refusal says the last send is blocked.

Imported lazily: when a send is refused, and when a paused turn is released or
acted on -- never at boot.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from typing import Any

from loguru import logger

from tldw_chatbook.Chat.console_turn_preparation import (
    CARD_OWNED_PAUSES,
    SHELF_RELEASABLE_PAUSES,
    ConsolePreparationPauseKind,
    ConsoleTurnPreparationState,
)

#: The trace-blocked pauses whose card offers Cancel send (TASK-33621.6).
TRACE_CARD_PAUSES = frozenset(
    {
        ConsolePreparationPauseKind.TRACE_CALL,
        ConsolePreparationPauseKind.TRACE_PROVENANCE,
    }
)

#: What the shelf says about a send refused behind a paused one; the same words
#: as the controller's own refusal (``_submit_draft_body``).
LAST_SEND_BLOCKED_REASON = "Last send is blocked; resolve it first."
#: What it says about a send cancelled on its trace card over a follow-up.
CANCELLED_TRACE_SEND_REASON = "Send canceled; your message is kept here."


class ConsoleLastSendBlockedError(RuntimeError):
    """A send refused because a paused send holds its conversation."""

    def __init__(self) -> None:
        super().__init__(f"{LAST_SEND_BLOCKED_REASON} Use the buttons on its card.")


class ConsoleRestoreNeedsComposerError(RuntimeError):
    """Restore refused: the composer holds other text it must not replace."""

    def __init__(self) -> None:
        super().__init__("Recovery live draft changed; refusing ambiguous merge.")


def slot_refusal(store: Any, session_id: str, fallback: str) -> RuntimeError:
    """Say why a conversation's admission slot could not be claimed.

    Args:
        store: The Console chat store that refused the claim.
        session_id: The refused send's session.
        fallback: The copy when no paused send holds the slot.

    Returns:
        The refusal to raise: `ConsoleLastSendBlockedError` behind a paused
        send, else a RuntimeError carrying ``fallback``.
    """
    current = store.preparation_for_session(session_id)
    if getattr(current, "state", None) is ConsoleTurnPreparationState.PAUSED:
        return ConsoleLastSendBlockedError()
    return RuntimeError(fallback)


def shelve_send_behind_trace_card(runtime: Any, store: Any, intent: Any) -> bool:
    """Move a composer send refused behind a trace card onto the shelf.

    A trace card's own message has normally left the composer (its turn is
    saved); other pauses leave it there. A Stop during that save keeps it even
    behind a trace card, so a draft untouched since the paused send captured it
    is that send's own and stays put: shelved, it would be offered again after
    the card sent it. The shelf shows its oldest entry, so a message that would
    sit unseen behind one stays too, as does a draft edited since the press.

    Args:
        runtime: The Console runtime owning the unsent-turn shelf.
        store: The Console chat store.
        intent: The refused `ConsoleReceivedTurnIntent`.

    Returns:
        True when the message and its attachments moved to the shelf.
    """
    inputs, session_id = intent.inputs, intent.session_id
    current = store.preparation_for_session(session_id)
    if (
        inputs.input_origin != "composer"
        or getattr(current, "state", None) is not ConsoleTurnPreparationState.PAUSED
        or current.pause_kind not in TRACE_CARD_PAUSES
        or current.input_draft_revision == inputs.draft_revision
        or runtime.recoveries_for_session(session_id)
        or not store.session_inputs_are_current(inputs)
        or not store.commit_session_input_draft(inputs)
    ):
        return False
    from .console_runtime import _ConsoleTurnCustodyInputs, _ConsoleTurnCustodyRecord
    from .console_turn_context import ConsoleTurnCustodyRequest

    attachments = store.transfer_pending_attachments_to_turn(
        session_id, intent.turn_id, inputs._attachment_ids
    )
    record = _ConsoleTurnCustodyRecord(
        turn_id=intent.turn_id,
        session_id=session_id,
        # Never submitted: the shelf entry reads its ids and draft only.
        request=ConsoleTurnCustodyRequest(
            intent.turn_id, session_id, inputs.draft, configuration=None
        ),
        inputs=_ConsoleTurnCustodyInputs(attachments=attachments),
        store=store,
        received_intent=intent,
    )
    runtime._record_turn_recovery(record, reason=LAST_SEND_BLOCKED_REASON)
    try:
        runtime._project_received_input(record, draft_committed=True)
    except Exception as error:  # noqa: BLE001 - the shelf already holds the message.
        logger.debug(
            "Shelved send projection failed (exception_type={})", type(error).__name__
        )
    return True


def saved_send_attachments(controller: Any, preparation_id: str) -> tuple[Any, ...]:
    """Return the attachments a saved send took from its chat (TASK-79127).

    Read before Cancel, which drops them with the send.

    Args:
        controller: The Console chat controller that saved the send.
        preparation_id: The send's preparation id.

    Returns:
        The attachments as they were staged, in order; empty when it had none.
    """
    saved = controller._durable_postcommit_continuations.get(preparation_id)
    return saved.prepared.attachments if saved and saved.prepared else ()


def return_cancelled_trace_send(
    runtime: Any,
    controller: Any,
    held: Any,
    attachments: tuple[Any, ...],
    sync_draft: Callable[[], object],
) -> None:
    """Give a send cancelled on its trace card back to its own chat, at once.

    TASK-68143: a trace pause comes after the save, so the composer is empty
    and no unsent turn is kept; Cancel deletes the question, the last copy.
    Its text and attachments become the chat's draft again, or an unsent turn
    when another text is there. Called before the card's repaint, which may be
    cut off or find another chat in front.

    Args:
        runtime: The Console runtime owning the unsent-turn shelf, or None.
        controller: The Console chat controller.
        held: The send's preparation, as it was on the card.
        attachments: What `saved_send_attachments` read before the Cancel.
        sync_draft: Reconciles the composer with the active chat's draft. Run
            first, so a tab change still under way cannot save the emptied
            composer over the text; and last, so a shown chat's composer has it.
    """
    store, text, session_id = controller.store, held.executed_draft, held.session_id
    if not (text.strip() or attachments) or trace_card_returns_draft(
        store.preparation_by_id(held.preparation_id), held.preparation_id
    ):
        return  # Nothing to give, or Cancel was refused: the card still has it.
    with suppress(Exception):
        sync_draft()
    if own_draft_takes_it_back(store, session_id, text):
        store.restore_transferred_pending_attachments(session_id, attachments)
        store.set_session_draft(session_id, text)
    elif runtime is not None and any(row.id == session_id for row in store.sessions()):
        from .console_runtime import _ConsoleTurnCustodyInputs, _ConsoleTurnCustodyRecord
        from .console_turn_context import ConsoleTurnCustodyRequest

        turn_id = held.preparation_id  # its own turn ended with the save
        request = ConsoleTurnCustodyRequest(
            turn_id, session_id, text, configuration=None
        )
        runtime._record_turn_recovery(
            _ConsoleTurnCustodyRecord(
                turn_id,
                session_id,
                request,
                inputs=_ConsoleTurnCustodyInputs(attachments=attachments),
            ),
            reason=CANCELLED_TRACE_SEND_REASON,
        )
    with suppress(Exception):
        sync_draft()


def shelf_releasable(preparation: Any, preparation_id: str) -> bool:
    """Whether ``preparation`` is exactly this send, in a pause the shelf ends.

    Args:
        preparation: The session's current preparation, if any.
        preparation_id: The paused send's preparation id.

    Returns:
        True only for that preparation, PAUSED for retrieval, a destination
        that is not ready, or persistence; False for anything else, including
        a projection that carries no state.
    """
    return (
        getattr(preparation, "preparation_id", None) == preparation_id
        and getattr(preparation, "state", None) is ConsoleTurnPreparationState.PAUSED
        and getattr(preparation, "pause_kind", None) in SHELF_RELEASABLE_PAUSES
    )


def trace_card_returns_draft(preparation: Any, preparation_id: str) -> bool:
    """Whether Cancel on this send's trace card gives its message back.

    TASK-33621.6: Cancel on "Trace capture blocked" ended the send but left
    the composer empty; the typed message was only in the transcript.

    Args:
        preparation: The session's current preparation, if any.
        preparation_id: The paused send's preparation id.

    Returns:
        True only for that preparation, PAUSED on a trace card.
    """
    return (
        getattr(preparation, "preparation_id", None) == preparation_id
        and getattr(preparation, "state", None) is ConsoleTurnPreparationState.PAUSED
        and getattr(preparation, "pause_kind", None) in TRACE_CARD_PAUSES
    )


def card_owned_pause(preparation: Any, preparation_id: str | None) -> bool:
    """Whether ``preparation`` is exactly this send, paused where only its card acts.

    Args:
        preparation: The preparation to test, if any.
        preparation_id: The paused send's preparation id.

    Returns:
        True only for that preparation, PAUSED in a ``CARD_OWNED_PAUSES`` pause.
    """
    return (
        preparation_id is not None
        and getattr(preparation, "preparation_id", None) == preparation_id
        and getattr(preparation, "state", None) is ConsoleTurnPreparationState.PAUSED
        and getattr(preparation, "pause_kind", None) in CARD_OWNED_PAUSES
    )


def card_holds_refusal(controller: Any, preparation_id: str | None) -> bool:
    """Whether a refused send's unsent turn is kept off the shelf for its card.

    TASK-33621.18: a shelf entry beside a capture card survived the card's
    Send without capture or Save & Send, then offered Restore for an
    answered prompt. Review: the turn must still be recorded -- it alone
    holds the send's attachments, which the card's Cancel gives back -- so
    the runtime keeps it, held, until the card settles it.

    Args:
        controller: The Console chat controller that refused the send.
        preparation_id: The refused send's preparation id, if it made one.

    Returns:
        True when that preparation is PAUSED in a card-owned pause.
    """
    lookup = getattr(getattr(controller, "store", None), "preparation_by_id", None)
    if preparation_id is None or not callable(lookup):
        return False
    return card_owned_pause(lookup(preparation_id), preparation_id)


def clear_answered_draft(store: Any, session_id: str, sent: str, *, inputs: Any) -> bool:
    """Clear only the original prepared draft after its card accepted the turn.

    ``inputs`` is captured before the card acts, and only when its revision
    matches the preparation's original input revision. Save & Send can change
    the conversation binding; cleanup still requires the same session object,
    incarnation, draft revision and text. It grants no dispatch authority.
    The existing UI reconciliation projects the resulting revision.
    """
    if inputs is None or not sent.strip() or inputs.draft.strip() != sent.strip():
        return False
    from .console_received_intent import _replace_session_draft_locked

    with store._preparation_lock:
        try:
            current = store.session_input_snapshot(session_id)
        except KeyError:
            return False
        if (
            inputs._store_ref() is not store
            or inputs._session_ref() is not current._session_ref()
            or inputs.incarnation_id != current.incarnation_id
            or inputs.draft_revision != current.draft_revision
            or inputs.draft != current.draft
        ):
            return False
        session = current._session_ref()
        _replace_session_draft_locked(session, "")
    store._publish_session_draft_handoff(session, "")
    return True


def release_unsent_turn_preparation(
    controller: Any, session_id: str, preparation_id: str
) -> bool:
    """Cancel one exact shelf-releasable paused preparation, keeping the draft.

    Args:
        controller: The Console chat controller that owns the preparation.
        session_id: The unsent turn's session.
        preparation_id: The preparation the turn's send paused.

    Returns:
        True when that preparation was paused in a shelf-releasable pause and
        is now cancelled; False when it is gone, live, or paused otherwise.
    """
    store = controller.store
    if not shelf_releasable(store.preparation_for_session(session_id), preparation_id):
        return False
    draft = store.session_draft(session_id)
    try:
        controller.cancel_library_preparation(preparation_id)
    finally:
        # Cancelling restores the sent text as the draft; a discarded (or
        # already restored) turn must not come back that way -- not even when
        # the cancel then fails, which propagates so the shelf keeps the turn.
        if store.session_draft(session_id) != draft:
            store.set_session_draft(session_id, draft)
    current = store.preparation_for_session(session_id)
    return current is None or current.preparation_id != preparation_id


def own_draft_takes_it_back(store: Any, session_id: str, sent_text: str) -> bool:
    """Whether a cancelled send may go back into its own (unshown) draft.

    TASK-33621.20: a card Cancel that finishes after a tab switch returns the
    message to its own conversation's stored draft instead of the composer.
    Like the composer refill, that must never replace a follow-up typed there
    meanwhile; the store's cancel keeps such a draft, so it no longer matches.

    Args:
        store: The Console chat store.
        session_id: The cancelled send's session.
        sent_text: The text the send carried.

    Returns:
        True when that draft is empty or is the sent text put back.
    """
    try:
        draft = store.session_draft(session_id).strip()
    except KeyError:  # the conversation is gone
        return False
    return draft in {"", sent_text.strip()}


def stop_cancelled_send(result: Any, session_id: str, preparation_id: str) -> bool:
    """Whether a card action ended with Stop cancelling this send, unsent.

    TASK-33621.59 review: Stop pressed while a card action's save ran (Retry
    send after a failed save) and that save failed too. The controller then
    cancels the send as Cancel send would and puts its text back, so the card
    settles it like its own Cancel: the unsent turn and its attachments go
    back to the draft instead of onto the shelf.

    Args:
        result: The card action's controller result.
        session_id: The paused send's session.
        preparation_id: The paused send's preparation id.

    Returns:
        True only for an unaccepted STOPPED result for exactly this send that
        records the draft revision its text went back as.
    """
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus

    return (
        not getattr(result, "accepted", False)
        and getattr(result, "terminal_status", None) is ConsoleRunStatus.STOPPED
        and getattr(result, "cancelled_draft_revision", None) is not None
        and getattr(result, "session_id", None) == session_id
        and getattr(result, "preparation_id", None) == preparation_id
    )


def take_draft_for_resend(store: Any, preparation_id: str, typed: str = "") -> str:
    """Empty a paused send's own draft: its card is sending it (TASK-33621.143).

    A composer send keeps its text as the draft until it is accepted. An
    ordinary send then takes that text out from in front of anything typed
    meanwhile; a card's Retry has no capture to do that with, so a follow-up
    typed while it searched stayed glued to the sent message, and the next
    Enter sent that message again. Emptied here, only the follow-up is left.

    Args:
        store: The Console chat store.
        preparation_id: The paused send's preparation id.
        typed: The message as typed, when the send expanded it (``@file``).

    Returns:
        The draft taken out, for `card_action_finished` to put back; "" when
        the draft is empty or is not this send's any more, and stays.
    """
    paused = store.preparation_by_id(preparation_id)
    if paused is None:
        return ""
    draft = store.session_draft(paused.session_id)
    if not draft.strip() or draft.strip() not in {
        typed.strip(),
        paused.executed_draft.strip(),
    }:
        return ""
    moved = store.move_paused_send_draft(preparation_id, expected=draft, draft="")
    return draft if moved else ""


def card_action_started(
    runtime: Any, controller: Any, preparation_id: str, action: str
) -> str:
    """Offer the paused send nowhere else while its card acts on it.

    Args:
        runtime: The Console runtime owning the unsent-turn shelf, or None.
        controller: The Console chat controller.
        preparation_id: The paused send's preparation id.
        action: The card action; every one but "cancel" sends the turn.

    Returns:
        The draft taken out of the composer for the action, or "".
    """
    hold = getattr(runtime, "hold_turn_recoveries_for_preparation", None)
    typed = (hold(preparation_id) if callable(hold) else None) or ""
    if action == "cancel":
        return ""
    return take_draft_for_resend(controller.store, preparation_id, typed)


def _turn_saved(store: Any, preparation_id: str, question_id: str | None) -> bool:
    """Whether this send's message is already saved, whatever its result said.

    TASK-67411: an action that fails just after the save reports a refusal, and
    Continue can answer a held question that saving the chat then stores;
    offered on the shelf, that message would be sent twice.
    """
    with suppress(KeyError):  # the question is gone
        if question_id and store.get_message(question_id).persisted_message_id:
            return True
    fingerprint = store.durable_acceptance_fingerprint_for(preparation_id)
    if fingerprint is None:
        return False
    if preparation_id in store._durable_tombstones:  # committed and retired
        return True
    commit = store.durable_turn_commit_for(preparation_id, fingerprint=fingerprint)
    return commit is not None


def card_action_finished(
    runtime: Any,
    controller: Any,
    preparation_id: str,
    *,
    accepted: bool,
    return_to_composer: bool,
    interrupted: bool = False,
    cancelled_draft_revision: int | None = None,
    taken: str = "",
    question_id: str | None = None,
) -> Any:
    """Settle the shelf after a card action on a paused send.

    Args:
        runtime: The Console runtime owning the unsent-turn shelf, or None.
        controller: The Console chat controller.
        preparation_id: The paused send's preparation id.
        accepted: The action sent the turn (a recorded save counts too).
        return_to_composer: The action was a Cancel that took effect and the
            composer is empty -- or, after a tab switch, the turn's own draft
            is free (`own_draft_takes_it_back`) -- so the turn goes back there.
        interrupted: The action raised or was cancelled -- opening the
            Console terminal removes the card mid-action -- so no card is
            known to cover a re-pause and the shelf offers the turn again.
        taken: What `card_action_started` took out of the composer. A send
            that paused again, or never started, gets it back there, unless
            a follow-up was typed meanwhile.
        question_id: The send's question row; a stored one is never offered.

    Returns:
        The unsent turn put back as the draft (its ``draft`` is the text to
        load), or None.
    """
    if accepted or _turn_saved(controller.store, preparation_id, question_id):
        if runtime is not None:
            runtime.forget_turn_recoveries_for_preparation(preparation_id)
        return None
    current = controller.store.preparation_by_id(preparation_id)
    if shelf_releasable(current, preparation_id):
        # Paused again: the card covers it and the shelf stays clear, unless
        # the action was interrupted and may have taken the card with it.
        if interrupted and runtime is not None:
            runtime.unhold_turn_recoveries_for_preparation(preparation_id)
        if taken:
            controller.store.move_paused_send_draft(
                preparation_id, expected="", draft=taken
            )
        return None
    # A card-owned pause stays held even when the action was interrupted: its
    # card is drawn from that pause and is the only thing that can end it.
    if runtime is None or card_owned_pause(current, preparation_id):
        return None
    if return_to_composer:
        return runtime.return_turn_recovery_to_draft(
            preparation_id, expected_draft_revision=cancelled_draft_revision
        )
    runtime.unhold_turn_recoveries_for_preparation(preparation_id)
    return None
