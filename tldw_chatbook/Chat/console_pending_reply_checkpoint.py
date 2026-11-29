"""A pre-provider reply row's own dispatch checkpoint (TASK-33621.195).

Regenerate, Edit & resend and Continue save an empty ``accepted`` reply row
before the provider is called (``ConsolePromptMixinService.accept_attempt``).
Until this task that row had no device-local checkpoint, so after a crash it
reopened as the inert checkpoint-free owner: no Retry, no Discard, and copy that
could not say who sent it. Now:

* the reply row is saved with a checkpoint (origin ``manual``, the turn's
  frozen Library authority and destination) in the same transaction, and the
  owner is published in flight, so every way the reply ends settles it;
* provider entry takes the reply's dispatch lock and moves the checkpoint
  ``accepted`` -> ``dispatch_started`` with the existing compare-and-swap,
  exactly as a normal send's ``transition_checkpoint`` does.

Owner decision 2026-11-29 (Q3): Retry rebuilds a Regenerate or an Edit &
resend from the chat history before the reply, as it rebuilds a normal send.
It cannot rebuild a Continue (its request runs through the selected message
and adds a continuation instruction) or a pinned prefill, so those checkpoints
are marked can't-be-rebuilt with the existing flag: Retry is disabled for the
existing reason and Discard is offered. Wake and goal rows
(``save_pending_reply``) have no user row to anchor a checkpoint and run under
the automatic-work budget, so they stay checkpoint-free and inert.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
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


def pending_reply_checkpoint(
    controller: Any,
    *,
    owner_id: str,
    route: ConsoleRequestRoute,
    prefill: str | None,
    prefill_from_one_shot: bool,
    turn_context: Any,
    attempt_id: str,
) -> ConsolePendingReplyCheckpoint | None:
    """Return the checkpoint a reply row saved now is written with, or ``None``.

    A temporary chat has no durable checkpoint, and a reply whose mix-in
    attempt id is not the turn's Library attempt id cannot satisfy the
    checkpoint's identity, so both keep dev's checkpoint-free row.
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
    preparation_id = str(uuid4())
    return ConsolePendingReplyCheckpoint(
        preparation_id=preparation_id,
        attempt_id=attempt_id,
        frozen_authority=authority,
        resolved_destination=destination,
        reconstructability=ConsoleDispatchReconstructability(
            attachments_reconstructable=True,
            evidence_reconstructable=True,
            prefill_reconstructable=(
                prefill is None
                and not prefill_from_one_shot
                and route is not ConsoleRequestRoute.CONTINUE
            ),
            opaque_reference=f"opaque:{preparation_id}",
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


__all__ = ["pending_reply_checkpoint", "pending_reply_dispatch_entry"]
