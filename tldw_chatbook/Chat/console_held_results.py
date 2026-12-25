"""Let the user send a held agent result to Main, or stop owing it (TASK-48481).

A wake that was blocked, or cut off, leaves its results for review, and nothing
automatic may try them again (ADR-135). These are the two explicit ways on. A
send is one new attempt through the ordinary wake delivery; whatever it does not
get past leaves the result held, and nothing about the press is remembered.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from loguru import logger

from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
from tldw_chatbook.Chat.console_queued_wake import shows
from tldw_chatbook.DB.held_results import (
    dismiss_held_results,
    held_results,
    unconfirmed_chains,
)

NOT_READY = "Chatbook is still checking earlier work. Try again in a moment."
MAIN_BUSY = "Main is already working in this chat. Try again when it is done."
NO_SLOT = "Not sent: no run slot is free. Try again when another run is done."
OTHER_BRANCH = "Switch to the branch that asked for it to send it."
NOT_SENT = "Nothing was sent."
_REFUSED = {
    "conversation_wake_active": MAIN_BUSY,
    "result_not_held": "The held results have changed. Refresh and try again.",
    "runtime_owner_replaced": "Another Chatbook has taken over this profile's agents.",
    "generation_budget": "Not sent: the automatic-work limits allow no turn.",
    "wall_budget": "Not sent: the automatic-work limits allow no time.",
}


@dataclass(frozen=True)
class HeldView:
    """What the run list may offer for one chat's held results."""

    run_ids: frozenset[str] = frozenset()
    sendable: tuple[str, ...] = ()
    may_have_reached: bool = False
    #: Why nothing can be sent now, or None.
    refusal: str | None = None

    @property
    def summary(self) -> str:
        """The line above the buttons; the warning comes before any press."""
        count = len(self.run_ids)
        if not count:
            return ""
        text = "1 result is held" if count == 1 else f"{count} results are held"
        elsewhere = count - len(self.sendable)
        if self.may_have_reached:
            text += (
                ". An earlier try may already have reached Main, so sending again "
                "can repeat work."
            )
        else:
            text += " and " + ("was" if count == 1 else "were") + " not given to Main."
        if elsewhere and self.sendable:
            text += f" {elsewhere} on another branch will stay held."
        return f"{text} {self.refusal}" if self.refusal else text

    @property
    def send_label(self) -> str:
        return "Send again" if self.may_have_reached else "Send to Main"


@dataclass(frozen=True)
class HeldActions:
    """The run list's calls for one chat, bound to its wake coordinator."""

    read: Callable[[], Awaitable[HeldView]]
    send: Callable[[Collection[str]], Awaitable[str | None]]
    dismiss: Callable[[Collection[str]], Awaitable[None]]


def held_actions(wake: Any, conversation_id: str) -> HeldActions:
    """Bind the run list's actions to one chat."""
    return HeldActions(
        partial(held_view, wake, conversation_id),
        partial(send_held, wake, conversation_id),
        partial(dismiss_held, wake, conversation_id),
    )


@dataclass(eq=False)
class HeldSend:
    """One press of Send, from its slot to its acceptance."""

    run_ids: tuple[str, ...]
    chain_id: str | None = None
    source_chains: tuple[str, ...] = ()
    copy: str | None = None
    outcome: asyncio.Future[str | None] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )

    def claimed(self, chain_id: str, source_chains: Collection[str]) -> None:
        """Note the send's own chain, and those its results still wait on."""
        self.chain_id, self.source_chains = chain_id, tuple(source_chains)

    def refused(self, reason: str) -> None:
        """Keep the ledger's reason for the user."""
        self.copy = _REFUSED.get(reason, NOT_SENT)

    def begun(self) -> None:
        """The turn was accepted: this press is spent."""
        if not self.outcome.done():
            self.outcome.set_result(None)

    def ended(self, copy: str | None = None) -> None:
        """The delivery is over; without an acceptance, nothing was sent."""
        if not self.outcome.done():
            self.outcome.set_result(self.copy or copy or NOT_SENT)


async def held_view(wake: Any, conversation_id: str) -> HeldView:
    """Read a chat's held results and whether they can be sent now.

    Args:
        wake: The chat's wake coordinator.
        conversation_id: The chat.

    Returns:
        The held results; empty when there are none.
    """
    database = wake._runs_db()
    if database is None:
        return HeldView()
    held = await _read_held(wake, database, conversation_id)
    if not held:
        return HeldView()
    sources = await wake._agent_runs_call(
        "settlement",
        database,
        database.queued_wake_sources,
        conversation_id,
        tuple(item.run_id for item in held),
    )
    session_id = wake._resolve_session_id(conversation_id)
    store = wake._controller.store
    here = [
        item
        for item in held
        if session_id is not None and shows(store, session_id, sources[item.run_id])
    ][: wake.MAX_RESULTS_PER_ATTEMPT]
    refusal = _refusal(wake, conversation_id, session_id)
    if refusal is None and not here:
        refusal = (
            "Its request cannot be found, so it can only be dismissed."
            if all(sources[item.run_id] is None for item in held)
            else OTHER_BRANCH
        )
    return HeldView(
        frozenset(item.run_id for item in held),
        tuple(item.run_id for item in here),
        any(item.may_have_reached for item in (here or held)),
        refusal,
    )


async def _read_held(wake: Any, database: Any, conversation_id: str) -> tuple:
    held = await wake._agent_runs_call(
        "settlement", database, held_results, database, conversation_id
    )
    wake._held_chains[conversation_id] = frozenset(item.chain_id for item in held)
    return held


async def refresh_held(wake: Any, conversation_id: str) -> None:
    """Keep what the notice offers in step with the ledger; never raises."""
    if wake._disposed:  # Retirement counts every later read against the app.
        return
    before, database = wake.holds_results(conversation_id), wake._runs_db()
    if database is None:
        return
    with contextlib.suppress(Exception):  # The run list reads it again.
        await _read_held(wake, database, conversation_id)
    session_id = wake._resolve_session_id(conversation_id)
    if session_id and wake.holds_results(conversation_id) != before:
        wake._notify_ui(session_id)


def _refusal(wake: Any, conversation_id: str, session_id: str | None) -> str | None:
    """Why this chat cannot take a send now, or None."""
    if wake._recovery_failure_reason is not None or not wake._recovery_ready:
        return NOT_READY
    if (
        session_id is None
        or wake._disposed
        or conversation_id in wake._conversation_fences
    ):
        return NOT_SENT
    if conversation_id in wake._active:
        return MAIN_BUSY
    copy = wake._controller.send_refusal_copy(session_id)
    if copy is None and not wake._priority_allows(session_id, user_sent=True):
        return NO_SLOT
    return copy


async def send_held(
    wake: Any, conversation_id: str, run_ids: Collection[str]
) -> str | None:
    """Start one new turn with these held results.

    Args:
        wake: The chat's wake coordinator, on its own loop.
        conversation_id: The chat.
        run_ids: The held results the user was shown.

    Returns:
        None once the turn is accepted, otherwise why nothing was sent.
    """
    session_id = wake._resolve_session_id(conversation_id)
    refusal = _refusal(wake, conversation_id, session_id)
    if refusal is not None:
        return refusal
    sent = HeldSend(tuple(run_ids))
    if not wake._start_delivery(conversation_id, session_id, sent):
        return NO_SLOT
    # Closing the list stops waiting for the turn, not the turn.
    return await asyncio.shield(sent.outcome)


def refused_copy(wake: Any, session_id: str, before: Any) -> str | None:
    """The chat's own words for a turn stopped before its acceptance.

    ``before`` is the chat's state at the press; an unchanged one says nothing.
    """
    state = wake._controller.run_state_for(session_id)
    blocked = state.status is ConsoleRunStatus.BLOCKED and state is not before
    return state.visible_copy if blocked else None


#: Dismissals under way; the event loop alone would not keep them alive.
_DISMISSALS: set[asyncio.Task[None]] = set()


async def dismiss_held(
    wake: Any, conversation_id: str, run_ids: Collection[str]
) -> None:
    """End the notice for these held results without sending them.

    Args:
        wake: The chat's wake coordinator.
        conversation_id: The chat.
        run_ids: The held results the user was shown.
    """
    # Closing the list cancels its caller: the notice must still end.
    task = asyncio.create_task(_dismiss(wake, conversation_id, run_ids))
    _DISMISSALS.add(task)
    task.add_done_callback(_DISMISSALS.discard)
    await asyncio.shield(task)


async def _dismiss(wake: Any, conversation_id: str, run_ids: Collection[str]) -> None:
    database = wake._runs_db()
    dismissed = await wake._agent_runs_call(
        "settlement",
        database,
        dismiss_held_results,
        database.automatic_work,
        conversation_id,
        run_ids,
    )
    if not dismissed:
        return
    with wake._registry_lock:
        chains = {wake._result_chains.pop(run_id, None) for run_id in dismissed}
    await asyncio.to_thread(
        wake._discard_pending_results, conversation_id, dismissed, clear_attention=True
    )
    await end_held_notice(wake, conversation_id, chains)
    await refresh_held(wake, conversation_id)
    session_id = wake._resolve_session_id(conversation_id)
    if session_id:
        wake._notify_ui(session_id)


async def end_held_notice(
    wake: Any, conversation_id: str, chains: Collection[str | None]
) -> None:
    """Stop announcing chains that hold no result any more.

    A queued agent whose end nobody confirmed keeps its own notice. Never raises:
    the results are settled already, whatever happens to their notice.
    """
    database = wake._runs_db()
    try:
        unconfirmed = await wake._agent_runs_call(
            "settlement", database, unconfirmed_chains, database, conversation_id
        )
        held = await _read_held(wake, database, conversation_id)
    except Exception as exc:  # noqa: BLE001 - the next start reads them again
        logger.warning(
            "held results notice not updated (exception_type={})", type(exc).__name__
        )
        return
    with wake._registry_lock:
        waiting = {item.chain_id for item in held} | {
            wake._result_chains.get(run_id)
            for run_id in wake._pending.get(conversation_id, ())
        }
        for chain_id in chains:
            key = (conversation_id, chain_id)
            if chain_id in waiting or key not in wake._paused:
                continue
            if chain_id in unconfirmed:
                wake._paused[key] = "interrupted_work"
            else:
                wake._paused.pop(key)
