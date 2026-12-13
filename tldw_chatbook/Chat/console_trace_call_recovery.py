"""Trace-blocked send recovery that is not an unknown delivery (TASK-33621.6).

A send paused on the "Trace capture blocked" card never sent the call that
failed: its trace reservation failed before the provider adapter. These
helpers keep that fact when the user acts on the card, instead of
escalating to the unknown-delivery panel ("Retry anyway may send a
duplicate request") that is meant for a request which may have reached the
provider without a known outcome.

Loaded on first use, never at UI-ready (ADR-097 boot ratchet).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from tldw_chatbook.Chat.console_chat_models import ConsoleRunState
from tldw_chatbook.Chat.console_turn_preparation import (
    ConsolePreparationPauseKind,
    ConsolePreparationTransition,
    ConsoleTurnPreparationState,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_controller import (
        ConsoleChatController,
        ConsoleSubmitResult,
    )


@dataclass(frozen=True, slots=True)
class TraceProviderRejection:
    """A provider's definitive HTTP refusal of one call (TASK-33621.5)."""

    provider: str
    status_code: int
    meaning: str


@dataclass(frozen=True, slots=True)
class TraceCallProviderContact:
    """Whether a paused send reached the provider, for the card (TASK-33621.5).

    Attributes:
        contacted: "yes" when a call of this send got a provider outcome,
            "no" when none crossed the dispatch checkpoint, else "unknown".
        rejection: The provider's last definitive HTTP refusal, if any (a
            ``TraceProviderRejection``: provider, status_code, meaning).
        capture_unconfirmed: Set once a Capture-On Retry was refused because
            the failed reservation's outcome is unknown; from then on only
            Send without capture (or Cancel) can continue the send.
        history_trimmed: How many earlier messages the refused request left
            out to fit the model's context window (TASK-45922); 0 otherwise.
    """

    contacted: Literal["yes", "no", "unknown"]
    rejection: object | None = None
    capture_unconfirmed: bool = False
    history_trimmed: int = 0


def provider_contact_for_pause(
    gateway: object,
    signals: object,
    *,
    dispatch_started: bool,
    failure: object = None,
) -> TraceCallProviderContact:
    """Derive the card's provider-contacted fact for a send that just paused.

    Args:
        gateway: The provider gateway that ran the send.
        signals: The send's stream signals.
        dispatch_started: Whether a call of this send crossed the durable
            dispatch checkpoint, which immediately precedes adapter entry.
        failure: The pause's ``TraceCallPersistenceError``; its count of
            messages the request left out to fit the window is kept. A Retry
            re-raises with the first failure as its boundary, so that is read
            too.

    Returns:
        The recorded fact; never "yes" without a provider outcome.
    """
    history_trimmed = getattr(failure, "history_trimmed", 0) or getattr(
        getattr(failure, "boundary", None), "history_trimmed", 0
    )
    if not dispatch_started:
        return TraceCallProviderContact("no", history_trimmed=history_trimmed)
    contact_for = getattr(gateway, "trace_provider_contact", None)
    contact = contact_for(signals) if callable(contact_for) else None
    if contact is None or not contact[0]:
        return TraceCallProviderContact("unknown", history_trimmed=history_trimmed)
    return TraceCallProviderContact("yes", contact[1], history_trimmed=history_trimmed)


#: TASK-45922: the run line for a send refused because its request left out
#: earlier messages to fit the model's context window. The trace cannot record
#: that (ADR-337 admits a rewritten history only behind a conversation memory),
#: so Retry stops at the same card, and so does every later message of the chat
#: while capture is on. (A captured plain-path request also ignores a
#: compaction memory today, so the copy does not offer /compact.)
TRIMMED_HISTORY_RUN_COPY = (
    "Trace capture cannot record a chat trimmed to fit the model's context "
    "window. Send without capture, or turn Capture off for this chat."
)


def trace_call_pause_copy(contact: TraceCallProviderContact) -> str:
    """The run line for a send that just paused on the trace card."""
    if contact.history_trimmed:
        return TRIMMED_HISTORY_RUN_COPY
    return "Trace capture could not start. Retry, Send without capture, or Cancel."


def trimmed_history_copy(dropped: int, contacted: str) -> tuple[str, str, str]:
    """The card's Problem and Impact for a send refused for a trimmed history.

    Args:
        dropped: How many earlier messages the request left out.
        contacted: The send's provider-contacted fact ("yes", "no", "unknown").

    Returns:
        ``("", problem, impact)``; the card keeps its own title.
    """
    reached = {
        "yes": "The provider was contacted earlier in this send; this request "
        "was not sent.",
        "unknown": "It is not known whether the provider was contacted.",
    }.get(contacted, "The provider was not contacted.")
    return (
        "",
        "Problem: Earlier messages were left out to fit the model's context "
        f"window ({dropped} dropped), and trace capture cannot record a request "
        "that drops history it already recorded.",
        f"Impact: {reached} While Capture is on, later messages in this chat "
        "stop here too. Choose Send without capture for this one, or turn "
        "Capture off for this chat.",
    )


#: The card's status line when Capture On cannot be retried.
UNCONFIRMED_RESERVATION_COPY = (
    "Trace capture could not be confirmed for this send, so it was not "
    "retried. Send without capture, or Cancel send."
)


def repause_unconfirmed_trace_call(
    controller: ConsoleChatController,
    preparation_id: str,
) -> ConsoleSubmitResult | None:
    """Put a Capture-On retry whose reservation is unknown back on its card.

    Args:
        controller: The Console chat controller resuming the send.
        preparation_id: The send Retry capture resumed.

    Returns:
        The refusal the card shows, or ``None`` when the send is no longer
        the accepted, unsent preparation (the caller then fails closed).
    """
    current = controller._preparation_by_id(preparation_id)
    if current is None or current.state is not ConsoleTurnPreparationState.ACCEPTED:
        return None
    paused = controller.store.compare_and_set_preparation(
        current.session_id,
        ConsolePreparationTransition(
            preparation_id=preparation_id,
            expected_state=ConsoleTurnPreparationState.ACCEPTED,
            new_state=ConsoleTurnPreparationState.PAUSED,
            pause_kind=ConsolePreparationPauseKind.TRACE_CALL,
            new_attempt_id=None,
        ),
    )
    if paused is None:
        return None
    contact = controller._trace_call_provider_contacts.get(preparation_id)
    controller._trace_call_provider_contacts[preparation_id] = (
        replace(contact, capture_unconfirmed=True)
        if isinstance(contact, TraceCallProviderContact)
        else TraceCallProviderContact("unknown", capture_unconfirmed=True)
    )
    controller._set_run_state(
        ConsoleRunState.blocked(UNCONFIRMED_RESERVATION_COPY),
        session_id=current.session_id,
    )
    return controller._prepared_action_refusal(paused, UNCONFIRMED_RESERVATION_COPY)


__all__ = [
    "TRIMMED_HISTORY_RUN_COPY",
    "UNCONFIRMED_RESERVATION_COPY",
    "TraceCallProviderContact",
    "TraceProviderRejection",
    "provider_contact_for_pause",
    "repause_unconfirmed_trace_call",
    "trace_call_pause_copy",
    "trimmed_history_copy",
]
