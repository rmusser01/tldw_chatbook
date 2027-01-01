"""A send refused before dispatch reads 'Not sent', not 'accepted'.

TASK-34100.5 AC#3 (entry-exit-handoff-03). A durable turn that the context
preflight refuses (it cannot fit the selected model) keeps its fail-closed
dispatch owner, so the user can still Retry or Discard it. That owner's
recovery panel read 'Response accepted; waiting for dispatch.' with an enabled
Retry -- a delay, not a block. Retry replays the accepted turn exactly as it
was accepted (its provider, model, reply limit and window are frozen), so it
can only meet the same refusal: live, Retry after switching model with Alt+M
failed again under the old model. This module presents such an owner as not
sent, with Retry disabled and the working path named instead: change the
setting, Discard, then Resend the message (Resend uses current settings).
Since TASK-34350 a composer send that cannot fit is refused before it is
committed, so this owner arises only for a send that skips that check (a
queued prompt, or one that keeps the composer as a buddy-conversation send
does).

Which turns were refused before dispatch is recorded here, by assistant
message id, not in the store (review round 1, F8: the store is over its size
budget). The card's presentation (``derive_dispatch_recovery_presentation``)
and the controller's Retry both read it, so Retry is refused for any caller,
not just on the card (F13). The record is in memory: after a restart the owner
presents as an ordinary accepted turn again, as before.

The overflow refusal itself is decided in ``ConsoleCompactionPreflight``
(``console_context_compaction``), which reaches the controller only through
``_context_overflow_alert`` and ``_block_context_preflight``. The controller
remembers each alert copy the first returns and notes a block when the second
receives one of them, so that module keeps no record of its own (it is at its
size budget).

TASK-46522: the second seam's body lives here (``block_context_preflight``),
and it words an Ask stop after commit. A turn whose owner keeps its card (a
recovery Retry, or a saved send whose hold probe failed) cannot be sent again
while the card is pending, so its copy names the card's Retry, and the card,
as that stop restored it, offers the hold's "Send without compacting" beside
it until a press reaches provider entry. This record is in memory too: a
relaunch reads the turn as accepted again.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from typing import Any

from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_DISPATCH_NOT_HELD_REASON,
    CONSOLE_DISPATCH_UNREADABLE_REASON,
    CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON,
    ConsoleDispatchRecoveryAction,
    ConsoleDispatchRecoveryActionId,
    ConsoleDispatchRecoveryKind,
    ConsoleDispatchRecoveryState,
)

_RETRIES = (
    ConsoleDispatchRecoveryActionId.RETRY_RESPONSE,
    ConsoleDispatchRecoveryActionId.RETRY_ANYWAY,
)

NOT_SENT_COPY = (
    "Not sent — this message doesn't fit the selected model. Change a setting "
    "above, then Discard and Resend the message."
)
RETRY_DISABLED_REASON = (
    "Retry resends to the same model and limit — Discard, then Resend"
)


def present_predispatch_block(
    recovery: ConsoleDispatchRecoveryState,
) -> ConsoleDispatchRecoveryState:
    """Return the recovery owner as a not-sent block.

    Args:
        recovery: The fail-closed dispatch owner of the refused turn.

    Returns:
        The same owner with not-sent copy, no duplicate-request warning, and
        Retry disabled with the reason; Discard is unchanged.
    """
    actions = tuple(
        replace(action, enabled=False, disabled_reason=RETRY_DISABLED_REASON)
        if action.action_id is ConsoleDispatchRecoveryActionId.RETRY_RESPONSE
        else action
        for action in recovery.actions
    )
    return replace(recovery, visible_copy=NOT_SENT_COPY, warning="", actions=actions)


#: How many refused turns are remembered; the oldest is forgotten first, so
#: the record cannot grow with a long session (review round 1, F13).
MAX_NOTED_BLOCKS = 256
#: Assistant message ids (globally unique) of turns refused before dispatch.
_NOTED: "OrderedDict[str, None]" = OrderedDict()


def note_predispatch_block(message_id: str) -> None:
    """Record that ``message_id``'s turn was refused before dispatch."""
    _NOTED.pop(message_id, None)
    _NOTED[message_id] = None
    while len(_NOTED) > MAX_NOTED_BLOCKS:
        _NOTED.popitem(last=False)


def is_predispatch_block(message_id: str) -> bool:
    """Whether ``message_id``'s turn was refused before dispatch."""
    return message_id in _NOTED


#: Recent context-overflow alert copies, bounded like the block record.
_ALERTS: "OrderedDict[str, None]" = OrderedDict()


def remember_overflow_alert(alert: str | None) -> str | None:
    """Record a context-overflow alert's copy and return it unchanged."""
    if alert:
        _ALERTS.pop(alert, None)
        _ALERTS[alert] = None
        while len(_ALERTS) > MAX_NOTED_BLOCKS:
            _ALERTS.popitem(last=False)
    return alert


def note_if_overflow_alert(message_id: str, copy: str) -> None:
    """Note ``message_id``'s turn as refused when ``copy`` is an overflow alert.

    Other preflight refusals (a compaction threshold, a changed character, a
    continuation conflict) keep the ordinary recovery card.
    """
    if copy in _ALERTS:
        note_predispatch_block(message_id)


#: Assistant message ids whose turn stopped at the Ask threshold and kept its
#: card, bounded like the block record (TASK-46522): their cards offer Send
#: without compacting until a press of that card reaches provider entry
#: (``forget_threshold_stop``). A press refused before then, or whose start
#: fails, keeps the offer.
_HELD: "OrderedDict[str, None]" = OrderedDict()


def _note_threshold_stop(message_id: str) -> None:
    _HELD.pop(message_id, None)
    _HELD[message_id] = None
    while len(_HELD) > MAX_NOTED_BLOCKS:
        _HELD.popitem(last=False)


def forget_threshold_stop(message_id: str) -> bool:
    """End ``message_id``'s offer: its request reached provider entry.

    ``ProviderEntryGate`` calls it as a card press's start begins, and the
    held continuation's provider entry calls it for every resume (a trace
    card's Retry or Send without capture too): the request may go out from
    here, and a card that comes back after it (a press cancelled while its
    start committed: delivery unknown) did not stop at the threshold.

    Args:
        message_id: The turn's assistant message id.

    Returns:
        Whether the card offered it, for ``restore_threshold_stop``.
    """
    if message_id not in _HELD:
        return False
    del _HELD[message_id]
    return True


def restore_threshold_stop(message_id: str) -> None:
    """Offer it again: the press's start failed, so nothing went out.

    Args:
        message_id: The turn's assistant message id.
    """
    _note_threshold_stop(message_id)


def _send_label(retry: ConsoleDispatchRecoveryAction) -> str:
    """The hold's answer, warned like the Retry it presses (ADR-079)."""
    if retry.action_id is ConsoleDispatchRecoveryActionId.RETRY_ANYWAY:
        return "Send anyway without compacting"
    return "Send without compacting"


def block_copy(store: Any, session_id: str, message_id: str, copy: str) -> str:
    """Note a turn the preflight refused and return the copy it shows.

    An Ask stop after commit (``THRESHOLD_STOP_COPY``) says "send again", but
    a turn with a dispatch owner keeps its recovery card, and a new message is
    refused while the card is pending: a card's own Retry raises to keep it,
    and the store fails any other durable owner closed. Only a saved chat
    reaches this stop (a temporary chat has no durable history to compact),
    and a turn with no owner, such as an agent wake, is marked Failed. A turn
    that keeps its card is told to use the card's Retry, and its card offers
    Send without compacting from now on (TASK-46522).

    Args:
        store: The Console chat store that owns the turn's recovery.
        session_id: The turn's session.
        message_id: The turn's assistant message id.
        copy: The preflight's refusal copy.

    Returns:
        The copy for the refused turn's run line and System row.
    """
    from tldw_chatbook.Chat.console_context_budget_copy import (
        THRESHOLD_STOP_COPY,
        threshold_card_copy,
    )

    note_if_overflow_alert(message_id, copy)
    if copy != THRESHOLD_STOP_COPY:
        return copy
    owner = store.dispatch_recovery_for_session(session_id)
    if owner is None or owner.assistant_message_id != message_id:
        return copy
    retry = next((a for a in owner.actions if a.action_id in _RETRIES), None)
    if retry is None:
        return copy
    _note_threshold_stop(message_id)
    return threshold_card_copy(retry.label, _send_label(retry))


def block_context_preflight(
    controller: Any, session_id: str, assistant_message_id: str, visible_copy: str
) -> Any:
    """Refuse one turn before dispatch; ``_block_context_preflight``'s body.

    Moved here from the controller (TASK-46522), which forwards to it.

    Args:
        controller: The Console chat controller.
        session_id: The refused turn's session.
        assistant_message_id: The refused turn's reply.
        visible_copy: The refusal copy (``block_copy`` may reword it).

    Returns:
        The blocked submit result, for a turn with no recovery card of its own.

    Raises:
        ConsoleDispatchSettlementError: The turn is its recovery card's:
            nothing went out, so the card comes back with this copy
            (TASK-33621.224). Also from ``mark_message_failed`` when a first
            attempt's durable owner fails closed (the store refuses to fail
            an accepted turn that never went out), so its card follows.
    """
    from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunState
    from tldw_chatbook.Chat.console_chat_store import ConsoleDispatchSettlementError
    from tldw_chatbook.Chat.console_queued_wake import wake_failure_copy

    store = controller.store
    visible_copy = wake_failure_copy(visible_copy)
    # TASK-33621.3: copy first; a durable accepted turn fails closed below.
    visible_copy = block_copy(store, session_id, assistant_message_id, visible_copy)
    if not is_repeat_of_last_row(store, session_id, visible_copy):
        controller._append_failure_system_row(session_id, visible_copy)
    controller._set_run_state(
        ConsoleRunState.blocked(visible_copy), session_id=session_id
    )
    controller._preflight_block_copies[assistant_message_id] = visible_copy
    recovery = store.dispatch_recovery_for_session(session_id)
    if (
        recovery is not None
        and recovery.recovery_needed
        and recovery.assistant_message_id == assistant_message_id
    ):
        raise ConsoleDispatchSettlementError(visible_copy)
    try:
        store.mark_message_failed(assistant_message_id)
    except (KeyError, ValueError):
        pass
    controller._preflight_block_copies.pop(assistant_message_id, None)
    return ConsoleSubmitResult(True, True, visible_copy)


def _offer_send_uncompacted(
    recovery: ConsoleDispatchRecoveryState,
) -> ConsoleDispatchRecoveryState:
    """Offer the hold's answer after the card's Retry, enabled as it is."""
    retry = next((a for a in recovery.actions if a.action_id in _RETRIES), None)
    if retry is None:
        return recovery
    at = recovery.actions.index(retry) + 1
    offer = ConsoleDispatchRecoveryAction(
        ConsoleDispatchRecoveryActionId.SEND_UNCOMPACTED,
        _send_label(retry),
        retry.enabled,
        retry.disabled_reason,
    )
    return replace(
        recovery, actions=(*recovery.actions[:at], offer, *recovery.actions[at:])
    )


def is_repeat_of_last_row(store: Any, session_id: str, copy: str) -> bool:
    """Whether the session already ends with this exact refusal row.

    A retried turn the preflight refuses again for the same reason must not
    append a second copy of the row it is already showing.
    """
    try:
        messages = store.messages_for_session(session_id)
    except Exception:  # noqa: BLE001 -- an unknown session appends as before
        return False
    for message in reversed(tuple(messages)):
        role = getattr(getattr(message, "role", None), "value", None)
        if role == "assistant" and getattr(message, "status", "") == "failed":
            continue  # the refused turn's own empty assistant row
        return role == "system" and getattr(message, "content", None) == copy
    return False


def presented_owner(
    recovery: ConsoleDispatchRecoveryState | None,
) -> ConsoleDispatchRecoveryState | None:
    """Return ``recovery`` as the user should see it.

    Args:
        recovery: The raw dispatch owner, or ``None``.

    Returns:
        The not-sent presentation when this exact turn was refused before
        dispatch; with Send without compacting beside its Retry while the
        card a threshold stop restored still offers it (disabled, like the
        Retry, while a press of that card is in flight); otherwise, and
        always while another window is writing the reply, ``recovery``
        unchanged.
    """
    if recovery is None or getattr(recovery, "held_elsewhere", False):
        # TASK-33621.195: another window is writing it; that is its one
        # reason, so it gets neither the not-sent presentation nor an offer.
        return recovery
    message_id = recovery.assistant_message_id
    if message_id in _NOTED:
        recovery = present_predispatch_block(recovery)
    if message_id in _HELD:
        recovery = _offer_send_uncompacted(recovery)
    return recovery


def resumes_exactly(store: Any, recovery: ConsoleDispatchRecoveryState) -> bool:
    """Whether Retry resumes the committed request instead of rebuilding it.

    The app still holds an accepted turn whose dispatch was never started, and
    its Retry sends that request as it was accepted, whatever the send changed
    on the way (TASK-33621.70). Its effect ledger goes when the turn settles,
    when its chat closes and on restart.

    Args:
        store: The Console chat store that owns the recovery.
        recovery: The raw dispatch owner.

    Returns:
        True while the store holds the turn's unfinished effect ledger.
    """
    preparation_id = recovery.preparation_id
    if recovery.kind is not ConsoleDispatchRecoveryKind.ACCEPTED or not preparation_id:
        return False
    with store.durable_preparation_lock:
        fingerprint = store.durable_acceptance_fingerprint_for(preparation_id)
        if fingerprint is None or store.durable_acceptance_retired(
            preparation_id, fingerprint
        ):
            return False
        effects = store.durable_postcommit_effects_for(
            preparation_id, fingerprint=fingerprint
        )
    return effects is not None and "checkpoint_transition" not in effects.completed


def current_offer(
    store: Any, recovery: ConsoleDispatchRecoveryState
) -> ConsoleDispatchRecoveryState:
    """Return ``recovery`` with Retry offered as it can be honored now.

    While the turn's effect ledger lives, Retry resumes the committed request,
    which only a controller that holds it can do. Otherwise it rebuilds the
    request, which only a reconstructable one allows. The app builds one
    controller per store, so in the app it holds every request the ledger names; a
    controller that does not refuses Discard too, which stays enabled as it was.

    Args:
        store: The Console chat store that owns the recovery.
        recovery: The raw dispatch owner.

    Returns:
        The owner whose Retry response is enabled when the store's current
        controller holds the committed request or, with no ledger, when it
        rebuilds the request exactly; the same object when that is what it
        already offers.
    """
    if (
        recovery.in_flight
        or recovery.checkpoint is None
        # TASK-33621.195: another window is writing this reply. Its card
        # disables every action with that one reason until the writer lets go.
        or getattr(recovery, "held_elsewhere", False)
    ):
        return recovery
    if resumes_exactly(store, recovery):
        held = store.holds_accepted_request(recovery.preparation_id)
        reason = "" if held else CONSOLE_DISPATCH_NOT_HELD_REASON
    else:
        rebuilt = recovery.reconstructable
        reason = "" if rebuilt else CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON
    actions = tuple(
        replace(action, enabled=not reason, disabled_reason=reason)
        if action.action_id is ConsoleDispatchRecoveryActionId.RETRY_RESPONSE
        else action
        for action in recovery.actions
    )
    if actions == recovery.actions:
        return recovery
    return replace(recovery, actions=actions)


async def rebuild_refusal(
    mixins: Any, session_id: str, recovery: ConsoleDispatchRecoveryState
) -> str:
    """Say why Retry may not rebuild an accepted send, or ``""`` when it may.

    The checkpoint's flags decide. A checkpoint an earlier build saved may call
    a send with prompt mix-ins rebuildable, so its recorded attempt is read too;
    a read that fails sends nothing and can be tried again (TASK-33621.70).

    Args:
        mixins: The chat's prompt mix-in service.
        session_id: The owner's session.
        recovery: The claimed dispatch owner.

    Returns:
        The refusal shown to the user, or an empty string.
    """
    from tldw_chatbook.Chat.console_prompt_mixins import MixinSnapshotUnavailableError

    if not recovery.reconstructable:
        return CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON
    try:
        snapshot = await mixins.retry_snapshot(
            session_id, assistant_message_id=recovery.assistant_message_id
        )
    except MixinSnapshotUnavailableError:
        return CONSOLE_DISPATCH_UNREADABLE_REASON
    return CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON if snapshot.items else ""


def claim_offered_action(
    store: Any,
    session_id: str,
    recovery: ConsoleDispatchRecoveryState,
    action_id: ConsoleDispatchRecoveryActionId,
    without_compacting: bool = False,
) -> tuple[ConsoleDispatchRecoveryState | None, str]:
    """Claim ``action_id`` only when the presented owner offers it enabled.

    The controller's Retry goes through here, so a turn refused before
    dispatch is refused for every caller, not only on its card (F13).

    Args:
        store: The Console chat store that owns the recovery.
        session_id: The owner's session.
        recovery: The raw dispatch owner.
        action_id: The recovery action to claim.
        without_compacting: The press is the card's Send without compacting,
            which must be offered; it claims the card's Retry (TASK-46522).

    Returns:
        ``(claimed owner, "")``, or ``(None, why)`` where ``why`` is the
        presented action's disabled reason, else a generic refusal.
    """
    recovery = current_offer(store, recovery)
    shown = presented_owner(recovery) or recovery
    offered = (
        ConsoleDispatchRecoveryActionId.SEND_UNCOMPACTED
        if without_compacting
        else action_id
    )
    action = next((a for a in shown.actions if a.action_id is offered), None)
    claimed = (
        store.claim_dispatch_recovery_action(session_id, action_id)
        if action is not None and action.enabled
        else None
    )
    if claimed is not None:
        return claimed, ""
    from tldw_chatbook.Chat.console_dispatch_repository import dispatch_claim_refusal

    held = dispatch_claim_refusal(store, session_id)  # TASK-33621.195: lock taken
    if held is not None:
        return None, held
    if action is not None and action.disabled_reason:
        return None, action.disabled_reason
    return None, "That response recovery action is unavailable."
