"""Apply the compaction admission result to turns without a hold card.

A composer send over the Ask compaction trigger is held before commit and
offered the hold card (TASK-34350). Continue, Regenerate and Retry cannot
show that card; on dev they committed an assistant row, marked it Failed and
explained afterwards. A deliberate policy hold never marks a turn Failed
(TASK-33621.4 AC#2), so these turns now stop before anything is committed,
with the numbers and the way forward; Edit & resend does the same. A queued
follow-up and a Persona Buddy reply cannot show it either; they are refused
before commit by ``refuse_without_card``: the queued entry returns to the
head of the queue, and Buddy keeps its text. A send with no preparation (a
"$" or "/" draft while exchange capture is off) has no card to show and is
refused by ``refuse_unprepared``; the composer keeps its text, and the
unsent-turn shelf lists it for Restore. An agent wake pauses its chain before
acceptance (``pause_wake_at_ask_trigger``, TASK-33621.80).

The controller imports this module at each call site, not at module scope:
it is needed only once a turn is sent, and the UI-ready module census
(ADR-097) does not budget for it or for its copy module.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_context_budget_copy import (
    ask_trigger_refusal_copy,
    wake_ask_pause_copy,
)
from tldw_chatbook.Chat.console_context_policy import ContextCompactionMode
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution
from tldw_chatbook.Chat.console_trace_provenance import ConsoleTraceCaptureMode

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnExecutionContext


async def refuse_turn_action(
    controller: Any, session_id: str, *args: Any, **kwargs: Any
) -> Any | None:
    """Run ``_turn_action_refusal`` as the last await before a replay's first row.

    Args:
        controller: The Console chat controller.
        session_id: The session the turn belongs to.
        *args: Passed on.
        **kwargs: Passed on.

    Returns:
        The blocked result to return, or None to go on.
    """
    from .console_store_first_persistence import wait_for_temporary_save

    refusal = await _turn_action_refusal(controller, session_id, *args, **kwargs)
    if refusal is None:
        await wait_for_temporary_save(controller.store, session_id)  # TASK-58637
    return refusal


async def _turn_action_refusal(
    controller: Any,
    session_id: str,
    resolution: Any,
    provider_messages: Sequence[dict[str, Any]],
    action: str,
    *,
    turn_context: ConsoleTurnExecutionContext,
    mixin_anchor_id: str | None,
    capture_mode: ConsoleTraceCaptureMode,
    prefill: str | None = None,
    turn_skill_bindings: tuple[str, ...] = (),
    skill_bundle_block: str = "",
    existing_reply_id: str | None = None,
) -> Any | None:
    """Refuse an unavailable compaction hold or a request that cannot fit.

    Args:
        controller: The Console chat controller.
        session_id: The session the turn belongs to.
        resolution: The turn's resolved provider.
        provider_messages: The turn's assembled request.
        action: What did not happen, e.g. ``"continued"``.
        turn_context: The frozen turn configuration, including its mix-ins.
        mixin_anchor_id: The synthetic user anchor, when the replay adds one.
        capture_mode: The route's frozen trace capture mode.
        prefill: Optional assistant prefix used by the replay.
        turn_skill_bindings: Exact admitted skill identities for this request.
        skill_bundle_block: Rendered bundled files included in the agent prompt.
        existing_reply_id: Failed reply being retried, if this replay owns one.

    Returns:
        The blocked result to return, or None to go on.
    """

    session = next(
        (row for row in controller.store.sessions() if row.id == session_id), None
    )
    if session is None:
        return None
    mode = controller._compaction_mode_for(session)
    if mode is ContextCompactionMode.OFF:
        return None
    from tldw_chatbook.Chat.console_action_capture import MIXIN_UNAVAILABLE_COPY
    from tldw_chatbook.Chat.console_prepared_request import (
        NATIVE_MESSAGE_ID_KEY,
        compose_current_mixin_messages,
    )
    from tldw_chatbook.Chat.console_prompt_mixin_models import MixinSnapshotUnavailableError

    # Use the same inputs as dispatch while leaving the saved trace source
    # alone. A run hook's context row is sent in both capture modes (ADR-337
    # amendment 2026-11-30, TASK-33620.1.18.1.9), so it is budgeted in both.
    budget_messages = list(provider_messages)
    mixins = turn_context.prompt_mixins
    if mixins.items:
        anchor_id = mixin_anchor_id or next(
            (
                row[NATIVE_MESSAGE_ID_KEY]
                for row in reversed(budget_messages)
                if row.get("role") == ConsoleMessageRole.USER.value
                and NATIVE_MESSAGE_ID_KEY in row
            ),
            "",
        )
        try:
            budget_messages = compose_current_mixin_messages(
                budget_messages,
                mixins,
                user_message_id=anchor_id,
                attempt_id=turn_context.library_authority.attempt_id,
            )
        except MixinSnapshotUnavailableError:
            if existing_reply_id is not None:
                return controller._block_context_preflight(
                    session_id=session_id,
                    assistant_message_id=existing_reply_id,
                    visible_copy=MIXIN_UNAVAILABLE_COPY,
                )
            return controller._block(session_id, MIXIN_UNAVAILABLE_COPY)
    hold, alert = await controller._assess_context_compaction(
        session_id=session_id,
        resolution=resolution,
        provider_messages=budget_messages,
        turn_context=turn_context,
        uncommitted_user_message_id=None,
        prefill=prefill,
        turn_skill_bindings=turn_skill_bindings,
        skill_bundle_block=skill_bundle_block,
    )
    if alert is not None:
        return controller._block(session_id, alert)
    if hold is None or mode is not ContextCompactionMode.ASK:
        return None
    return controller._block(
        session_id,
        ask_trigger_refusal_copy(
            action=action,
            used_tokens=hold.used_tokens,
            budget_tokens=hold.budget_tokens,
            trigger_tokens=hold.trigger_tokens,
            estimated=hold.estimated,
        ),
    )


def refuse_without_card(
    controller: Any,
    preparation: Any,
    hold: Any,
    *,
    origin: Any,
    queue_entry_id: str | None,
    preserve_composer: bool,
    alert: str | None = None,
) -> Any | None:
    """Refuse a queued or Buddy send before commit.

    Cancelling the preparation removes the send's transient echo. A queued
    send's result is not accepted, so the queue returns the entry to its head
    and pauses on "Start refused"; Buddy keeps its draft and shows the copy.

    Args:
        controller: The Console chat controller.
        preparation: The send's uncommitted preparation.
        hold: The Ask hold the probe found, or None below the trigger.
        origin: The send's submission origin.
        queue_entry_id: The claimed queue entry, for a queued send.
        preserve_composer: True for Buddy or phone input; keep the composer unchanged.
        alert: Capacity refusal from the same probe the composer uses.

    Returns:
        The refusal to return, or None to go on.
    """

    visible_copy = _send_refusal_copy(hold, alert, origin)
    if visible_copy is None:
        return None
    session_id = preparation.session_id
    controller._abandon_preparation(
        preparation.preparation_id, restore_draft=not preserve_composer
    )
    return _refuse_send(controller, session_id, visible_copy, origin, queue_entry_id)


def refuse_unprepared(
    controller: Any,
    session_id: str,
    hold: Any,
    *,
    echoed_user: Any,
    origin: Any,
    queue_entry_id: str | None,
    alert: str | None = None,
) -> Any | None:
    """Refuse a send that has no preparation, before commit.

    Without exchange capture a "$" or "/" draft gets no preparation, so it has
    no hold card. Its echo is dropped, the way cancelling a preparation drops
    it; the composer keeps its text, and the runtime lists the refused send
    as an unsent turn whose Restore puts it back once the composer is clear.

    Args:
        controller: The Console chat controller.
        session_id: The session the send belongs to.
        hold: The Ask hold the probe found, or None below the trigger.
        echoed_user: The send's uncommitted echo row, if any.
        origin: The send's submission origin.
        queue_entry_id: The claimed queue entry, for a queued send.
        alert: Capacity refusal from the same probe the composer uses.

    Returns:
        The refusal to return, or None to go on.
    """

    visible_copy = _send_refusal_copy(hold, alert, origin)
    if visible_copy is None:
        return None
    if echoed_user is not None:
        controller.store.delete_message(echoed_user.id)
    return _refuse_send(controller, session_id, visible_copy, origin, queue_entry_id)


async def pause_wake_at_ask_trigger(
    controller: Any,
    session: Any,
    authorization: Any,
    resolution: Any,
    turn_context: Any,
    notice: str,
) -> Any | None:
    """Pause an agent wake before acceptance when Ask would hold it.

    TASK-33621.80: a wake has no hold card and nobody waiting on it, so it
    neither compacts nor sends over the trigger on its own (ADR-052 Ask).
    Its chain pauses with its results kept (ADR-134) until the user decides:
    a compaction lifts the pause, as does leaving Ask; a message the user
    sends is their own turn. Nothing is committed and no turn is Failed.

    Args:
        controller: The Console chat controller.
        session: The session the wake would run in.
        authorization: The wake's live, not yet accepted, authority.
        resolution: The wake's resolved provider.
        turn_context: The wake's frozen turn configuration.
        notice: The wake notice the request would end with.

    Returns:
        The blocked result to return, or None to go on (below the trigger,
        a probe that could not run, or an authority that lapsed meanwhile,
        which acceptance then refuses as it refuses any lapsed wake).
    """

    if not isinstance(resolution, ConsoleProviderResolution):
        return None
    try:
        if controller._compaction_mode_for(session) is not ContextCompactionMode.ASK:
            return None
        # The request a wake sends: the chat's history, then its notice as a
        # trailing user-role entry (see the wake branch of the submit path).
        messages = [
            *controller._provider_messages_for_session(
                session.id, annotate_ids=True, turn_context=turn_context
            ),
            {"role": ConsoleMessageRole.USER.value, "content": notice},
        ]
    except Exception as exc:  # noqa: BLE001 - fail open, as the composer probe does
        logger.warning(
            "Wake compaction hold probe unavailable; exception_type={}",
            type(exc).__name__,
        )
        return None
    hold, _alert = await controller._assess_context_compaction(
        session_id=session.id,
        resolution=resolution,
        provider_messages=messages,
        uncommitted_user_message_id=None,
    )
    if hold is None:
        return None
    if not await controller._fleet_wake.pause_at_ask_trigger(authorization):
        return None
    return controller._block(
        session.id,
        wake_ask_pause_copy(
            used_tokens=hold.used_tokens,
            budget_tokens=hold.budget_tokens,
            trigger_tokens=hold.trigger_tokens,
            estimated=hold.estimated,
        ),
    )


def _send_refusal_copy(
    hold: Any, alert: str | None, origin: ConsoleSubmissionOrigin
) -> str | None:
    if alert is not None:
        return alert
    if hold is None:
        return None
    return ask_trigger_refusal_copy(
        action=(
            "sent from the queue"
            if origin is ConsoleSubmissionOrigin.QUEUED
            else "sent"
        ),
        used_tokens=hold.used_tokens,
        budget_tokens=hold.budget_tokens,
        trigger_tokens=hold.trigger_tokens,
        estimated=hold.estimated,
    )


def _refuse_send(
    controller: Any,
    session_id: str,
    visible_copy: str,
    origin: ConsoleSubmissionOrigin,
    queue_entry_id: str | None,
) -> Any:
    """Block the send and return its queue identity to the drain owner."""
    blocked = controller._block(session_id, visible_copy)
    return replace(
        blocked, session_id=session_id, origin=origin, queue_entry_id=queue_entry_id
    )
