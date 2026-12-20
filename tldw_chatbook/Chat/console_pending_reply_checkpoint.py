"""A pre-provider reply row's own dispatch checkpoint (TASK-33621.195).

Regenerate, Edit & resend and Continue save an empty ``accepted`` reply row
before the provider is called (``ConsolePromptMixinService.accept_attempt``).
Until this task that row had no device-local checkpoint, so after a crash it
reopened as the inert checkpoint-free owner: no Retry, no Discard, and copy that
could not say who sent it. Now:

* the reply's dispatch lock is taken, then the reply row is saved with a
  checkpoint (origin ``manual``, the turn's frozen Library authority and
  destination) in the same transaction, and the owner is published in flight,
  so every way the reply ends settles it and no other window acts on it;
* provider entry moves the checkpoint ``accepted`` -> ``dispatch_started``
  with the existing compare-and-swap, exactly as a normal send's
  ``transition_checkpoint`` does;
* a cancellation that ends the reply's stream unsettled hands it to recovery
  (which releases its lock), as a crash would.

Owner decision 2026-11-29 (Q3): Retry rebuilds a Regenerate or an Edit &
resend from the chat history before the reply, as it rebuilds a normal send.
It cannot rebuild a Continue (its request runs through the selected message
and adds a continuation instruction) or a pinned prefill, so those checkpoints
are marked can't-be-rebuilt with the existing flag: Retry is disabled for the
existing reason and Discard is offered. Nor, by the rule a normal send follows
(``send_reconstructability``, TASK-33621.70), can it rebuild a Regenerate or an
Edit & resend whose request differs from the rows a Retry rebuilds: prompt
mix-ins, a bound skill, a chat dictionary or world info, a synthetic
continuation row, or a system message the action built differently. Those are
marked the same way. A Retry that can rebuild the request resends exactly what
the action sent: the action searched no Library, so the Retry does not either
(owner decision 2026-11-30, "Send it exactly"); its checkpoint's reference
says it is a pending reply's (``is_pending_reply_checkpoint``). Wake and goal rows
(``save_pending_reply``) have no user row to anchor a checkpoint and run under
the automatic-work budget, so they stay checkpoint-free and inert.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any
from uuid import uuid4

from .console_dispatch_checkpoint import (
    ConsoleDispatchCheckpointState,
    ConsoleDispatchReconstructability,
    ConsoleDispatchResultStatus,
    ConsoleDispatchTransition,
    ConsolePendingReplyCheckpoint,
)
from .console_trace_provenance import ConsoleRequestRoute

#: The reconstructability reference of a pending reply's checkpoint, which no
#: normal send's checkpoint (``opaque:<preparation id>``) carries.
PENDING_REPLY_REFERENCE_PREFIX = "opaque:pending-reply:"


def is_pending_reply_checkpoint(checkpoint: Any) -> bool:
    """Whether ``checkpoint`` belongs to a pre-provider reply row saved by an action."""
    reference = getattr(
        getattr(checkpoint, "reconstructability", None), "opaque_reference", None
    )
    return isinstance(reference, str) and reference.startswith(
        PENDING_REPLY_REFERENCE_PREFIX
    )


def pending_reply_checkpoint(
    controller: Any,
    *,
    owner_id: str,
    route: ConsoleRequestRoute,
    prefill: str | None,
    prefill_from_one_shot: bool,
    turn_context: Any,
    attempt_id: str,
    skill_bindings: Sequence[object] = (),
    sent_messages: Sequence[Mapping[str, object]] | None = None,
    rebuild_rows: Callable[[], Sequence[Mapping[str, object]] | None] | None = None,
) -> ConsolePendingReplyCheckpoint | None:
    """Return the checkpoint a reply row saved now is written with, or ``None``.

    A temporary chat has no durable checkpoint, and a reply whose mix-in
    attempt id is not the turn's Library attempt id cannot satisfy the
    checkpoint's identity, so both keep dev's checkpoint-free row.

    Args:
        controller: The Console controller saving the reply row.
        owner_id: The reply's session.
        route: The action's request route.
        prefill: A pinned prefill the request carries, if any.
        prefill_from_one_shot: Whether a one-shot prefill was used.
        turn_context: The turn's frozen execution context.
        attempt_id: The mix-in attempt id the row is saved under.
        skill_bindings: Skills bound to the request.
        sent_messages: The request rows as they go to the provider.
        rebuild_rows: Reads the rows a Retry rebuilds this request from: the
            chat's history before the reply, read as ``retry_dispatch_recovery``
            reads it (see ``PendingReply``). Called only when nothing else
            already rules the rebuild out, since the read serializes the
            history (attached images included) on the event loop; ``None``,
            or a read that returns ``None``, is never counted as rebuildable.
    """
    authority = getattr(turn_context, "library_authority", None)
    destination = getattr(turn_context, "resolved_destination", None)
    if (
        controller.store.session_is_ephemeral(owner_id)
        or authority is None
        or destination is None
        or attempt_id != authority.attempt_id
    ):
        return None
    mixins = getattr(getattr(turn_context, "prompt_mixins", None), "items", ())
    prefill_reconstructable = (
        prefill is None
        and not prefill_from_one_shot
        # A native reasoning seed: a normal send's ``prefilled`` rule too.
        and getattr(turn_context, "reasoning_prefill", None) is None
        and route is not ConsoleRequestRoute.CONTINUE
    )
    rebuilds_exactly = False
    if prefill_reconstructable and not skill_bindings and not mixins:
        source = None if rebuild_rows is None else rebuild_rows()
        rebuilds_exactly = source is not None and _provider_visible(
            sent_messages or ()
        ) == _provider_visible(source)
    preparation_id = str(uuid4())
    return ConsolePendingReplyCheckpoint(
        preparation_id=preparation_id,
        attempt_id=attempt_id,
        frozen_authority=authority,
        resolved_destination=destination,
        reconstructability=ConsoleDispatchReconstructability(
            attachments_reconstructable=True,
            evidence_reconstructable=rebuilds_exactly,
            prefill_reconstructable=prefill_reconstructable,
            opaque_reference=f"{PENDING_REPLY_REFERENCE_PREFIX}{preparation_id}",
        ),
    )


def pending_reply_dispatch_entry(
    controller: Any,
    *,
    owner_id: str,
    assistant_message_id: str,
    preparation_id: str | None,
) -> Callable[[], Awaitable[None]]:
    """Return the provider-entry step for a reply saved with a checkpoint.

    It takes the reply's dispatch lock, then compare-and-swaps the checkpoint
    to ``dispatch_started`` and publishes it, before the provider is called. A
    cancellation that lands during the swap waits for the swap's thread and
    publishes what it committed, so a later settlement expects the real state
    (the TASK-22502 race the normal send guards the same way).
    """
    from .console_chat_models import ConsoleDispatchRecoveryKind
    from .console_dispatch_repository import acquire_dispatch_lock
    from .console_turn_preparation import ConsoleTurnPreparationState

    async def enter() -> None:
        store = controller.store
        owner = store.dispatch_recovery_for_session(owner_id)
        checkpoint = getattr(owner, "checkpoint", None)
        if (
            checkpoint is None
            or owner.assistant_message_id != assistant_message_id
            or owner.kind
            not in {
                ConsoleDispatchRecoveryKind.ACCEPTED,
                ConsoleDispatchRecoveryKind.DISPATCH_STARTED,
            }
        ):
            raise RuntimeError("Pending reply checkpoint changed before provider dispatch.")
        if not acquire_dispatch_lock(store, assistant_message_id):
            raise RuntimeError("Another window is writing this reply.")
        if checkpoint.state is ConsoleDispatchCheckpointState.ACCEPTED:
            repository = getattr(store.persistence, "console_dispatch_repository", None)
            if repository is None:
                raise RuntimeError("Durable dispatch repository is unavailable.")
            swap = asyncio.ensure_future(
                controller._run_durable_db_call(
                    repository.cas_state,
                    ConsoleDispatchTransition(
                        assistant_message_id=assistant_message_id,
                        expected_state=ConsoleDispatchCheckpointState.ACCEPTED,
                        expected_checkpoint_revision=checkpoint.checkpoint_revision,
                        expected_user_message_version=checkpoint.user_message_version,
                        expected_assistant_message_version=(
                            checkpoint.assistant_message_version
                        ),
                        new_state=ConsoleDispatchCheckpointState.DISPATCH_STARTED,
                        new_attempt_id=checkpoint.attempt_id,
                    ),
                )
            )
            cancelled = False
            while True:
                try:
                    result = await asyncio.shield(swap)
                    break
                except asyncio.CancelledError:
                    cancelled = True
                    if swap.done():
                        result = swap.result()
                        break
            if (
                result.status is not ConsoleDispatchResultStatus.COMMITTED
                or result.checkpoint is None
            ):
                raise RuntimeError("Pending reply checkpoint transition failed.")
            store.publish_durable_dispatch_checkpoint(
                owner_id, result.checkpoint, in_flight=True
            )
            if cancelled:
                raise asyncio.CancelledError
        if preparation_id is not None and not controller._transition_preparation(
            preparation_id,
            ConsoleTurnPreparationState.ACCEPTED,
            ConsoleTurnPreparationState.DISPATCH_STARTED,
        ):
            raise RuntimeError("Prepared turn changed before provider dispatch.")

    return enter


class PendingReply:
    """The controller's side of one pre-provider reply row it saves now.

    ``ConsoleChatController._stream_assistant_response_inner`` builds one when
    the reply row has not been saved yet, passes ``accept_kwargs`` to
    ``accept_attempt``, and hands back what the save returned to ``adopt``.
    """

    def __init__(
        self,
        controller: Any,
        owner_id: str,
        assistant_message_id: str,
        preparation_id: str | None,
        **spec: Any,
    ) -> None:
        self.controller = controller
        self.owner_id = owner_id
        self.assistant_message_id = assistant_message_id
        self.preparation_id = preparation_id
        self.saved_with = pending_reply_checkpoint(
            controller,
            owner_id=owner_id,
            rebuild_rows=lambda: _retry_rebuild_rows(
                controller, owner_id, assistant_message_id, spec.get("turn_context")
            ),
            **spec,
        )
        self.checkpoint: Any = None

    def accept_kwargs(self) -> dict[str, Any]:
        """The ``accept_attempt`` arguments that save the row with its checkpoint."""
        if self.saved_with is None:
            return {}
        return {"pending_checkpoint": self.saved_with}

    def adopt(
        self, saved: Any, entry: Callable[[], Awaitable[None]] | None
    ) -> Callable[[], Awaitable[None]] | None:
        """Keep the saved checkpoint; return the provider-entry step to run."""
        from .console_dispatch_checkpoint import ConsoleDispatchCheckpoint

        if not isinstance(saved, ConsoleDispatchCheckpoint):
            return entry
        self.checkpoint = saved
        # A native reasoning prefill brings its own entry step, which owns the
        # preparation's transition; the checkpoint's swap still runs first.
        swap = pending_reply_dispatch_entry(
            self.controller,
            owner_id=self.owner_id,
            assistant_message_id=self.assistant_message_id,
            preparation_id=self.preparation_id if entry is None else None,
        )
        if entry is None:
            return swap

        async def enter() -> None:
            await swap()
            await entry()

        return enter

    def settlement_failed(self) -> Any:
        """As a normal send's settlement failure: the reply keeps its owner."""
        from .console_chat_controller import (
            ConsoleRunStatus,
            ConsoleSubmitBlocker,
            ConsoleSubmitResult,
        )

        self.controller._restore_dispatch_recovery_after_settlement_failure(
            self.owner_id, self.assistant_message_id
        )
        return ConsoleSubmitResult(
            True,
            True,
            "Accepted turn is retained for recovery.",
            session_id=self.owner_id,
            assistant_message_id=self.assistant_message_id,
            terminal_status=ConsoleRunStatus.BLOCKED,
            blocker=ConsoleSubmitBlocker.DISPATCH_SETTLEMENT,
        )

    def cancelled(self) -> None:
        """Hand an unsettled reply to recovery when a cancellation ends its stream.

        A worker cancelled outright (not Stop, which settles the reply) would
        otherwise leave the owner in flight, its lock held, and every other
        window told the reply is still being written.
        """
        store = self.controller.store
        owner = store.dispatch_recovery_for_session(self.owner_id)
        if (
            self.checkpoint is not None
            and owner is not None
            and owner.assistant_message_id == self.assistant_message_id
            and owner.checkpoint is not None
            and not owner.recovery_needed
        ):
            store.mark_dispatch_recovery_needed(
                self.owner_id, self.assistant_message_id
            )


def _provider_visible(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """The rows to compare, without the two saved-id annotations.

    Only the persisted message and conversation ids are dropped: they name
    saved owners, never go out, and a re-read of the same history can spell
    them differently. The native message id stays in the comparison, because
    it decides which rows get thinking and continuation sidecars.
    """
    from .console_prepared_request import (
        PERSISTED_CONVERSATION_ID_KEY,
        PERSISTED_MESSAGE_ID_KEY,
    )

    hidden = {PERSISTED_MESSAGE_ID_KEY, PERSISTED_CONVERSATION_ID_KEY}
    return [{k: v for k, v in row.items() if k not in hidden} for row in rows]


def _retry_rebuild_rows(
    controller: Any, owner_id: str, assistant_message_id: str, turn_context: Any
) -> list[dict[str, Any]] | None:
    """The rows a Retry of this reply rebuilds its request from.

    The same read ``retry_dispatch_recovery`` makes (the chat's history before
    the reply), so comparing the action's request with them is like with like.
    A read that fails counts as not rebuildable.
    """
    try:
        return controller._provider_messages_for_session(
            owner_id,
            before_message_id=assistant_message_id,
            annotate_ids=True,
            turn_context=turn_context,
        )
    except Exception:  # noqa: BLE001 -- Retry is then not offered, never guessed
        return None


def refuse_pending_branch(
    controller: Any,
    session_id: str,
    taken: Any,
    error: ValueError,
    *,
    note_ids: tuple[str, ...] = (),
) -> Any:
    """Refuse a Regenerate or Edit & resend the store's branch guard stopped.

    Restores the original attempts the action took and drops any skipped-skill
    system notes appended before the refused sibling, then refuses with the
    reason (another window's reply, or this window's pending one).
    """
    from .console_dispatch_repository import pending_dispatch_branch_refusal
    from .console_action_capture import _drop_notes, restore_original_attempts

    if note_ids:
        _drop_notes(controller, session_id, note_ids)
    restore_original_attempts(controller, taken)
    return pending_dispatch_branch_refusal(controller, session_id, error)


def refuse_held_elsewhere(
    controller: Any, session_id: str, assistant_message_id: str
) -> Any:
    """Refuse a pending reply whose save found another owner in the chat.

    A Continue from a window that opened the chat before another window's
    reply started, or a Regenerate or Edit & resend that window started after
    the branch guard passed. As the guard's refusal: the owner is re-read so
    its card appears, and the reply row the action added fails with its reason.
    """
    from .console_dispatch_repository import pending_dispatch_refusal_copy

    return controller._block_context_preflight(
        session_id=session_id,
        assistant_message_id=assistant_message_id,
        visible_copy=pending_dispatch_refusal_copy(controller, session_id),
    )


__all__ = [
    "PENDING_REPLY_REFERENCE_PREFIX",
    "PendingReply",
    "is_pending_reply_checkpoint",
    "pending_reply_checkpoint",
    "pending_reply_dispatch_entry",
    "refuse_held_elsewhere",
    "refuse_pending_branch",
]
