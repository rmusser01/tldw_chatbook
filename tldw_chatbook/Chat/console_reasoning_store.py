"""Persistence and recovery operations for Console reasoning state."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_chatbook.Provider_Contract.provider_continuation import (
    read_provider_continuation_json,
    validate_continuation_restore,
)
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    dump_thinking_blocks_json,
    read_thinking_blocks_json,
)

from .console_chat_models import ConsoleChatMessage, ConsoleMessageRole
from .console_prefill import PINNED_PREFILL_METADATA_KEY

if TYPE_CHECKING:
    from tldw_chatbook.Agents.agent_models import ProviderContinuationEvent
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Provider_Contract.provider_continuation import (
        ContinuationRestoreTarget,
        ProviderContinuationCheckpoint,
    )

    from tldw_chatbook.Provider_Contract.thinking_blocks import ThinkingEnvelope

    from .console_chat_store import (
        ConsoleChatSession,
        ConsoleChatStore,
        ContinuationDurabilityResult,
    )
    from .reasoning_prefill import PrefillValue
    from .reasoning_prefill_persistence import PrefillPinPersistence, PrefillPinSave


def check_discard_children(
    store: ConsoleChatStore, session_id: str, message_id: str
) -> None:
    """Only transcript-only notices may survive removal of a blank checkpoint."""
    for child_id in store._subtree_ids(session_id, message_id)[1:]:
        child = store._message_or_raise(child_id)
        if (
            child.role is not ConsoleMessageRole.SYSTEM
            or child.persisted_message_id is not None
            or child_id in store._pending_persistence_message_ids
        ):
            raise RuntimeError("Interrupted run changed; reload before discarding.")


def remove_blank_owner(
    store: ConsoleChatStore, session_id: str, message_id: str
) -> None:
    """After a durable discard, keep local failure notices on the same branch."""
    active = store._message_is_on_active_path(message_id)
    children = store._children_by_parent[session_id]
    parent_id = store._native_parent_by_message.pop(message_id, None)
    notices = children.pop(message_id, [])
    siblings = children.get(parent_id, [])
    if message_id in siblings:
        index = siblings.index(message_id)
        siblings[index : index + 1] = notices
    for notice in notices:
        store._native_parent_by_message[notice] = parent_id
    if not siblings:
        children.pop(parent_id, None)
    store._nodes_by_session[session_id].pop(message_id, None)
    store._message_session_index.pop(message_id, None)
    store._restored_tree_message_ids.discard(message_id)
    store._pending_persistence_message_ids.discard(message_id)
    if store._active_leaf_by_session.get(session_id) == message_id:
        store._active_leaf_by_session[session_id] = parent_id
    if active:
        # Surviving notices are transient. Persist the last saved ancestor.
        store._persist_active_leaf(session_id, parent_id)
    store._recompute_active_path(session_id)
    store._bump_payload_revision(session_id)
    store._bump_conversation_context_epoch(session_id)


def prepare_provider_continuation_resume(
    self: ConsoleChatStore,
    message_id: str,
    *,
    expected_message_version: int,
    generation_token: int | None,
) -> ConsoleChatMessage:
    """Reopen the exact active owner for a replacement live answer buffer."""
    from .console_chat_store import require_continuation_persistence_support

    with self._generation_owner_scope(message_id):
        self._require_generation_attempt_locked(message_id, generation_token)
        message = self._message_or_raise(message_id)
        self._reject_quarantined_generation_mutation(message)
        checkpoint = message.provider_continuation
        if (
            message.role is not ConsoleMessageRole.ASSISTANT
            or checkpoint is None
            or checkpoint.state != "active"
            or not message.provider_continuation_actions_enabled
            or type(expected_message_version) is not int
            or message.provider_continuation_message_version != expected_message_version
        ):
            raise RuntimeError("Provider continuation owner changed before resume.")
        require_continuation_persistence_support(
            self.persistence,
            persistent=not self.session_is_ephemeral(
                self._message_session_index[message.id]
            ),
            required_version=checkpoint.schema_version,
        )
        reader = getattr(self.persistence, "get_message_version", None)
        if (
            not callable(reader)
            or reader(message.persisted_message_id) != expected_message_version
        ):
            raise RuntimeError("Provider continuation owner changed before resume.")
        message.content = ""
        message.status = "pending"
        self._begin_new_terminal_attempt(message)
        self._stream_chunks_by_message.pop(message.id, None)
        self._stream_materialized_counts.pop(message.id, None)
        self._bump_message_speech_revision(message.id)
        self._bump_payload_revision(self._message_session_index[message.id])
        return self._snapshot(message)


def _first_pin_snapshot_taken(
    store: ConsoleChatStore, session: ConsoleChatSession
) -> bool:
    """Check the first writer under its reservation lock before staging an edit."""
    if session.ephemeral:
        return session.id in store._ephemeral_promotion_reservations
    reservation = store._first_identity_reservations.get(session.id)
    if reservation is None:
        return False
    owner, _, committed = reservation
    # Ordinary persistence reserves immediately. A prepared turn may still
    # include edits up to its snapshot, taken under the preparation lock.
    return owner is None or committed or owner in store._durable_commit_in_flight


def _confirm_initial_reasoning_prefill_pin(
    self: ConsoleChatStore, session_id: str, revision: int
) -> None:
    """Publish the durable baseline after atomic creation without changing slots."""
    state = self._reasoning_prefill_states.get(session_id)
    session = self._sessions.get(session_id)
    if (
        not revision
        or state is None
        or state.pinned_revision != revision
        or session is None
    ):
        return
    status = self.reasoning_prefill_pin_status(session_id)
    try:
        read, version = self.persistence.read_reasoning_prefill(
            session.persisted_conversation_id
        )
    except Exception:  # noqa: BLE001 - preserve honest recovery without private diagnostics
        status.save_status = "failed"
        return
    if state.pinned_revision != revision:
        return
    if read.value != state.pinned_value:
        # Another writer superseded the initial pin before publication. Keep
        # the draft for review, but never admit it as the saved configuration.
        status.save_status = "failed"
        return
    status.conversation_version = version
    status.saved_revision = revision
    status.metadata_status = read.status
    status.save_status = "saved"
    self._reconcile_reasoning_prefill_intents(
        session_id, session.persisted_conversation_id
    )


def _pin_conversation_id(session: ConsoleChatSession) -> str | None:
    """Temporary chats may reference a transform source but never own its pin."""
    return None if session.ephemeral else session.persisted_conversation_id


def hydrate_reasoning_prefill_pin(
    self: ConsoleChatStore, session_id: str
) -> PrefillPinPersistence:
    """Explicitly load durable configuration; never rebuild next-send/retry state."""
    session = self._session_or_raise(session_id)
    state = self.reasoning_prefill_state(session_id)
    status = self.reasoning_prefill_pin_status(session_id)
    conversation_id = _pin_conversation_id(session)
    if conversation_id is None:
        return status
    if not self.supports_reasoning_prefill_pin(session_id):
        status.metadata_status = "unsupported"
        return status
    try:
        read, version = self.persistence.read_reasoning_prefill(conversation_id)
    except Exception:  # noqa: BLE001 - retain recoverable state without logging private inputs
        status.metadata_status = "unavailable"
        status.save_status = "failed"
        return status
    state.set_pinned(read.value)
    status.metadata_status = read.status
    status.conversation_version = version
    status.saved_revision = state.pinned_revision
    status.save_status = "clean"
    return status


def _uses_in_memory_db(persistence: object) -> bool:
    return getattr(getattr(persistence, "db", None), "is_memory_db", False) is True


async def _run_pin_io(
    persistence: object,
    operation: Callable[..., Any],
    *args: Any,
    read_only: bool = False,
) -> Any:
    """Keep memory SQLite on its owner and drain file I/O before cancellation."""
    if _uses_in_memory_db(persistence):
        return operation(*args)

    from tldw_chatbook.DB.base_db import run_owned_db_call_to_end

    return await run_owned_db_call_to_end(
        getattr(persistence, "db", None), operation, *args, _read_only=read_only
    )


async def refresh_reasoning_prefill_for_admission(
    self: ConsoleChatStore, session_id: str, *, creator: object, reads: set
) -> None:
    """Read the saved pin before selecting input for a new submission."""
    from .reasoning_prefill_persistence import PrefillUnavailableError

    session = self._session_or_raise(session_id)
    status = self.reasoning_prefill_pin_status(session_id)
    conversation_id = _pin_conversation_id(session)
    if (
        conversation_id is None
        or status.save_status in {"pending", "failed", "staged"}
        or not self.supports_reasoning_prefill_pin(session_id)
    ):
        return
    state = self.reasoning_prefill_state(session_id)
    revision = state.pinned_revision
    persistence = self.persistence

    def require_current() -> None:
        if (
            self._sessions.get(session_id) is not session
            or self.persistence is not persistence
            or _pin_conversation_id(session) != conversation_id
            or self._reasoning_prefill_states.get(session_id) is not state
            or state.pinned_revision != revision
            or status.save_status in {"pending", "failed", "staged"}
        ):
            raise PrefillUnavailableError("Reasoning prefill changed during admission.")

    def read_saved_pin():
        from tldw_chatbook.DB.base_db import operation_owned_connection

        with operation_owned_connection(persistence.db, read_only=True):
            return persistence.read_reasoning_prefill(conversation_id)

    from .console_preparation_reads import run_preparation_read

    try:
        if _uses_in_memory_db(persistence):
            # In-memory SQLite is connection-local. Read on its owning thread.
            read, version = persistence.read_reasoning_prefill(conversation_id)
        else:
            read, version = await run_preparation_read(
                read_saved_pin,
                creator=creator,
                session_id=session_id,
                reads=reads,
                require_current=require_current,
            )
    except PrefillUnavailableError:
        raise
    except Exception:  # noqa: BLE001 - provider admission fails closed
        require_current()
        status.metadata_status = "unavailable"
        return
    require_current()
    if version == status.conversation_version and read.status == status.metadata_status:
        return
    if state.pinned_value != read.value or status.metadata_status != read.status:
        state.set_pinned(read.value)
        self._bump_payload_revision(session_id)
    status.metadata_status = read.status
    status.conversation_version = version
    status.saved_revision = state.pinned_revision


async def refresh_reasoning_prefill_pin(
    self: ConsoleChatStore,
    session_id: str,
    *,
    expected_revision: int,
    origin_current: Callable[[], bool],
) -> PrefillPinPersistence:
    """Explicitly reload a durable baseline without publishing stale reads."""
    from .reasoning_prefill_persistence import PrefillUnavailableError

    session = self._session_or_raise(session_id)
    state = self.reasoning_prefill_state(session_id)
    status = self.reasoning_prefill_pin_status(session_id)
    persistence = self.persistence
    conversation_id = _pin_conversation_id(session)
    if (
        not origin_current()
        or state.editor_revision != expected_revision
        or status.save_status == "pending"
    ):
        raise PrefillUnavailableError("Reasoning prefill changed during refresh.")
    if conversation_id is None:
        return status
    if not self.supports_reasoning_prefill_pin(session_id):
        raise PrefillUnavailableError("Reasoning prefill persistence is unavailable.")
    read, version = await _run_pin_io(
        persistence, persistence.read_reasoning_prefill, conversation_id, read_only=True
    )
    if (
        not origin_current()
        or self._sessions.get(session_id) is not session
        or self.persistence is not persistence
        or _pin_conversation_id(session) != conversation_id
        or self._reasoning_prefill_states.get(session_id) is not state
        or self._reasoning_prefill_persistence.get(session_id) is not status
        or state.editor_revision != expected_revision
        or status.save_status == "pending"
    ):
        raise PrefillUnavailableError("Reasoning prefill changed during refresh.")
    state.set_pinned(read.value)
    status.metadata_status = read.status
    status.conversation_version = version
    status.saved_revision = state.pinned_revision
    status.save_status = "clean"
    self._bump_payload_revision(session_id)
    return status


def prepare_reasoning_prefill_pin_save(
    self: ConsoleChatStore,
    session_id: str,
    value: PrefillValue | None,
    *,
    expected_version: int | None = None,
    expected_revision: int | None = None,
    reset: bool = False,
) -> PrefillPinSave:
    """Capture save ownership and stage a recoverable draft on the owner thread."""
    from tldw_chatbook.DB.ChaChaNotes_DB import ConflictError

    from .reasoning_prefill import PrefillValidationError
    from .reasoning_prefill_persistence import (
        PrefillUnavailableError,
        PrefillPinSave,
    )

    session = self._session_or_raise(session_id)
    state = self.reasoning_prefill_state(session_id)
    status = self.reasoning_prefill_pin_status(session_id)
    if not self.supports_reasoning_prefill_pin(session_id):
        raise PrefillUnavailableError("Reasoning prefill persistence is unavailable.")
    if expected_revision is not None and state.pinned_revision != expected_revision:
        raise ConflictError("Reasoning prefill changed before save.")
    cid = _pin_conversation_id(session)
    if cid is not None and status.conversation_version is None:
        self.hydrate_reasoning_prefill_pin(session_id)
    if (
        status.metadata_status in {"invalid", "unknown", "unavailable", "unsupported"}
        and not reset
    ):
        raise PrefillValidationError("Reasoning prefill requires explicit recovery.")
    if reset and value is not None:
        raise PrefillValidationError("Reasoning prefill reset must clear the pin.")
    # Serialize only the in-memory edit with first persistence. After its
    # snapshot, leave the draft in the editor for an explicit versioned save.
    lock = (
        self._ephemeral_promotion_lock if session.ephemeral else self._preparation_lock
    )
    with lock:
        if _pin_conversation_id(session) != cid or (
            cid is None and _first_pin_snapshot_taken(self, session)
        ):
            raise ConflictError("Conversation is being saved. Retry the pin edit.")
        revision = state.set_pinned(value)
        session.has_user_work = True
        status.save_status = "pending" if cid is not None else "staged"
    self._bump_payload_revision(session_id)
    return PrefillPinSave(
        session_id,
        session,
        self.persistence,
        cid,
        revision,
        status.conversation_version if expected_version is None else expected_version,
        state.pinned_value,
        reset,
    )


def complete_reasoning_prefill_pin_save(
    self: ConsoleChatStore,
    request: PrefillPinSave,
    version: int | None,
    *,
    failed: bool = False,
) -> PrefillPinPersistence:
    """Publish a completion only to the same live owner and pin revision."""
    from .reasoning_prefill_persistence import PrefillPinPersistence

    session = self._sessions.get(request.session_id)
    state = self._reasoning_prefill_states.get(request.session_id)
    status = self._reasoning_prefill_persistence.get(request.session_id)
    if (
        session is not request.session_owner
        or _pin_conversation_id(session) != request.conversation_id
        or self.persistence is not request.persistence_owner
        or state is None
        or status is None
        or state.pinned_revision != request.revision
    ):
        return PrefillPinPersistence(save_status="superseded")
    if failed:
        status.save_status = "failed"
    elif version is not None:
        status.conversation_version = version
        status.saved_revision = request.revision
        status.metadata_status = "absent" if request.value is None else "valid"
        status.save_status = "saved"
    return status


async def save_reasoning_prefill_pin(
    self: ConsoleChatStore, session_id: str, value: PrefillValue | None, **kwargs: Any
) -> PrefillPinPersistence:
    """Stage and finish on the Console loop, running file-backed writes off-loop."""
    request = self.prepare_reasoning_prefill_pin_save(session_id, value, **kwargs)
    producer = self.sync_v2_chat_producer
    scope = {
        "server_profile_id": self.sync_v2_server_profile_id,
        "authenticated_principal_id": self.sync_v2_authenticated_principal_id,
        "workspace_scope": self.sync_v2_workspace_scope,
    }
    try:
        version = await _run_pin_io(
            request.persistence_owner if request.conversation_id is not None else None,
            self._write_reasoning_prefill_save,
            request,
        )
    except (Exception, asyncio.CancelledError):
        # A cancelled worker may have committed. The write has now retired,
        # so the matching editor can safely reload the durable baseline.
        # A temporary or unsaved chat already staged the edit in memory
        # and has no durable baseline to refresh.
        if request.conversation_id is not None:
            self.complete_reasoning_prefill_pin_save(request, None, failed=True)
        raise
    result = self.complete_reasoning_prefill_pin_save(request, version)
    # Publication failures do not undo the committed pin. Restore/startup
    # reconciliation retains the source intent and retries idempotently.
    if (
        version is not None
        and result.save_status == "saved"
        and producer is not None
        and scope["server_profile_id"] is not None
    ):
        result.sync_pending = True
        try:
            from tldw_chatbook.DB.base_db import run_owned_db_call_to_end

            source = getattr(producer, "source", None)
            publication = await run_owned_db_call_to_end(
                getattr(source, "db", source),
                producer.reconcile_reasoning_prefill_intents,
                conversation_id=request.conversation_id,
                _read_only=True,
                **scope,
            )
        except Exception:  # noqa: BLE001 - retain recoverable state without logging private inputs
            publication = {"status": "pending"}
        state = self._reasoning_prefill_states.get(session_id)
        if state is not None and state.pinned_revision == request.revision:
            result.sync_pending = publication.get("status") != "enqueued"
    return result


def _reconcile_reasoning_prefill_intents(
    self: ConsoleChatStore, session_id: str, conversation_id: str
) -> None:
    producer = self.sync_v2_chat_producer
    if producer is None or self.sync_v2_server_profile_id is None:
        return
    reconcile = getattr(producer, "reconcile_reasoning_prefill_intents", None)
    if not callable(reconcile):
        return
    status = self.reasoning_prefill_pin_status(session_id)
    try:
        result = reconcile(
            server_profile_id=self.sync_v2_server_profile_id,
            authenticated_principal_id=self.sync_v2_authenticated_principal_id,
            workspace_scope=self.sync_v2_workspace_scope,
            conversation_id=conversation_id,
        )
        status.sync_pending = result.get("status") != "enqueued"
    except Exception:  # noqa: BLE001 - retain recoverable state without logging private inputs
        status.sync_pending = True


def _hydrate_provider_continuations_from_persistence(
    self: ConsoleChatStore,
    session_id: str,
    conversation_id: str,
    nodes: list[ConsoleChatMessage],
    *,
    remote_active: bool = False,
    prepared_rows: object,
    hydration_not_prepared: object,
) -> list[ConsoleChatMessage]:
    """Tolerantly attach private checkpoints without exposing their data."""
    if prepared_rows is not hydration_not_prepared:
        if prepared_rows is None:
            self._quarantine_continuation_hydration(session_id, conversation_id)
            return nodes
        rows = prepared_rows
    else:
        database = getattr(self.persistence, "db", None) if self.persistence else None
        getter = getattr(database, "get_messages_for_conversation", None)
        if not callable(getter):
            self._quarantine_continuation_hydration(session_id, conversation_id)
            return nodes
        try:
            rows = getter(conversation_id, limit=100_000)
        except Exception:
            logger.warning("Console continuation restore was unavailable.")
            self._quarantine_continuation_hydration(session_id, conversation_id)
            return nodes
    by_persisted_id = {
        node.persisted_message_id: node
        for node in nodes
        if node.persisted_message_id is not None
    }
    for row in rows:
        persisted_id = str(row.get("id") or "")
        safe = read_provider_continuation_json(row.get("provider_continuation_json"))
        thinking = read_thinking_blocks_json(row.get("thinking_blocks_json"))
        node = by_persisted_id.get(persisted_id)
        if node is None and (
            safe.checkpoint is not None
            or safe.warning
            or thinking.envelope is not None
            or thinking.warning
        ):
            node = ConsoleChatMessage(
                id=persisted_id,
                role=ConsoleMessageRole.ASSISTANT,
                content=str(row.get("content") or ""),
                persisted_message_id=persisted_id,
                parent_message_id=(
                    str(row["parent_message_id"])
                    if row.get("parent_message_id") is not None
                    else None
                ),
            )
            nodes.append(node)
            by_persisted_id[persisted_id] = node
        if node is None:
            continue
        if thinking.envelope is not None:
            node.id = persisted_id
        node.provider_continuation = safe.checkpoint
        node.provider_continuation_warning = safe.warning
        node.provider_continuation_remote = bool(
            safe.checkpoint is not None and remote_active
        )
        version = row.get("version")
        node.provider_continuation_message_version = (
            version if type(version) is int else None
        )
        node.assistant_generation_state = row.get("assistant_generation_state")
        node.provider_continuation_actions_enabled = False
        node.thinking = thinking.envelope
        node.opaque_thinking_json = thinking.opaque_json
        node.thinking_warning = thinking.warning
        node.thinking_actions_enabled = (
            thinking.generation_actions_enabled and thinking.warning is None
        )
    from tldw_chatbook.Chat.console_conversation_hydration import (
        _refresh_console_message_parents,
    )

    _refresh_console_message_parents(nodes, rows)
    return nodes


def _presealed_continuation_finalizer(
    self: ConsoleChatStore,
    event: ProviderContinuationEvent,
    continuation_target: ContinuationRestoreTarget | None,
    checkpoint_finalizer: Callable[..., ProviderContinuationCheckpoint],
) -> Callable[..., ProviderContinuationCheckpoint]:
    """Seal a managed checkpoint before its owner's generation scope.

    The finalizer blocks on the plugin worker loop, and Stop on the owner
    loop waits for that scope (TASK-37653 review). The seal is a pure
    signature over its four arguments, so the locked write gets it back
    only for identical arguments; an owner that moved meanwhile refuses.
    Managed owners are pre-persisted (durable acceptance keeps native id ==
    persisted id), so a changed message id is a racing writer, not a Stop.
    """
    sealed: list[tuple[tuple[Any, ...], ProviderContinuationCheckpoint]] = []

    def seal(*inputs: Any) -> ProviderContinuationCheckpoint:
        sealed.append((inputs, checkpoint_finalizer(*inputs)))
        return sealed[-1][1]

    self._continuation_write_value(event, continuation_target, seal)

    def presealed(*inputs: Any) -> ProviderContinuationCheckpoint:
        if not sealed or sealed[0][0] != inputs:
            raise RuntimeError(
                "Continuation owner changed while sealing; reload and retry."
            )
        return sealed[0][1]

    return presealed


def _continuation_write_value(
    self: ConsoleChatStore,
    event: ProviderContinuationEvent,
    continuation_target: ContinuationRestoreTarget | None,
    checkpoint_finalizer: Callable[..., ProviderContinuationCheckpoint] | None,
) -> tuple[ConsoleChatMessage, ProviderContinuationCheckpoint, str] | None:
    """Validate a durable continuation event and resolve its sealed value.

    Returns ``None`` for an ephemeral run, which retains nothing.
    """
    from .console_chat_store import require_continuation_persistence_support

    context = event.context
    if context.durability == "ephemeral":
        return None
    if context.agent_kind != "primary" or not context.owner_message_id:
        raise RuntimeError("Durable continuation needs a distinct assistant owner.")
    message = self._message_or_raise(context.owner_message_id)
    self._reject_quarantined_generation_mutation(message)
    if message.role is not ConsoleMessageRole.ASSISTANT:
        raise RuntimeError("Durable continuation owner is unavailable.")
    persistence = self.persistence
    database = getattr(persistence, "db", None) if persistence is not None else None
    if database is None:
        raise RuntimeError(
            "Provider continuation could not be saved; retry or discard the interrupted run."
        )

    from .console_continuation_binding import (
        continuation_event_value,
        validate_durable_continuation_binding,
    )

    checkpoint, content = continuation_event_value(message, event)
    require_continuation_persistence_support(
        persistence, persistent=True, required_version=checkpoint.schema_version
    )
    session_id = self._message_session_index.get(message.id)
    if session_id is None:
        raise RuntimeError("Durable continuation owner is unavailable.")
    validate_durable_continuation_binding(
        message,
        checkpoint,
        continuation_target,
        self.dispatch_recovery_for_session(session_id),
        has_finalizer=checkpoint_finalizer is not None,
    )
    if checkpoint_finalizer is not None:
        conversation_id = self.persist_session_if_needed(session_id)
        if not conversation_id:
            raise RuntimeError("Durable managed continuation owner is unavailable.")
        checkpoint = checkpoint_finalizer(
            checkpoint,
            conversation_id,
            message.persisted_message_id or message.id,
            context.run_id,
        )
        validate_continuation_restore(checkpoint, continuation_target)
        if checkpoint.managed_resume is None:
            raise RuntimeError("Managed continuation seal is unavailable.")
    return message, checkpoint, content


def ensure_provider_continuation_durable(
    self: ConsoleChatStore,
    *,
    message_id: str,
    message_version: int,
    payload_hash: str,
) -> ContinuationDurabilityResult:
    """Require exact local intent durability and configured portable projection."""
    from .console_chat_store import ContinuationDurabilityResult

    from tldw_chatbook.Sync_Interop.chat_sync_source import (
        chat_sync_source_for,
        is_chat_sync_source_over,
    )

    source = chat_sync_source_for(getattr(self.persistence, "db", None))
    if source is None:
        return ContinuationDurabilityResult(
            False,
            "Local continuation storage is unavailable; save the message and retry.",
        )
    source_record = source.read_committed_chat_sync_intent(
        message_id=message_id,
        message_version=message_version,
        payload_hash=payload_hash,
    )
    if source_record is None:
        return ContinuationDurabilityResult(
            False,
            "Local continuation intent is stale or unavailable; save and retry.",
        )
    if self.sync_v2_server_profile_id is None:
        return ContinuationDurabilityResult(True, "local_intent_durable")

    producer = self.sync_v2_chat_producer
    if producer is None:
        return ContinuationDurabilityResult(
            False,
            "Portable sync projection is unavailable; restore sync configuration.",
        )
    repository = getattr(producer, "state_repository", None)
    if repository is None or getattr(repository, "is_durable", False) is not True:
        return ContinuationDurabilityResult(
            False,
            "Portable sync needs a file-backed state repository; configure one and retry.",
        )
    if not is_chat_sync_source_over(getattr(producer, "source", None), source.db):
        return ContinuationDurabilityResult(
            False,
            "Portable sync source does not match local continuation storage.",
        )
    reconcile = getattr(producer, "reconcile_chat_message_intent", None)
    if not callable(reconcile):
        return ContinuationDurabilityResult(
            False,
            "Portable sync projection is unavailable; restore sync configuration.",
        )
    try:
        projection = reconcile(
            server_profile_id=self.sync_v2_server_profile_id,
            authenticated_principal_id=self.sync_v2_authenticated_principal_id,
            workspace_scope=self.sync_v2_workspace_scope,
            message_id=message_id,
            message_version=message_version,
            payload_hash=payload_hash,
        )
        profile = repository.get_sync_v2_profile_state(
            server_profile_id=self.sync_v2_server_profile_id,
            authenticated_principal_id=self.sync_v2_authenticated_principal_id,
            workspace_scope=self.sync_v2_workspace_scope,
        )
        dataset_id = profile.get("dataset_id") if profile else None
        persisted_receipt = (
            repository.get_sync_v2_source_projection_receipt(
                server_profile_id=self.sync_v2_server_profile_id,
                authenticated_principal_id=self.sync_v2_authenticated_principal_id,
                workspace_scope=self.sync_v2_workspace_scope,
                dataset_id=dataset_id,
                domain="chat",
                source_entity_id=message_id,
                source_version=message_version,
                source_payload_hash=payload_hash,
            )
            if dataset_id
            else None
        )
    except Exception:
        return ContinuationDurabilityResult(
            False,
            "Portable sync projection failed; restore local sync state and retry.",
        )
    projected_receipt = (
        projection.get("receipt") if isinstance(projection, Mapping) else None
    )
    if (
        not isinstance(projection, Mapping)
        or projection.get("status") != "enqueued"
        or not isinstance(projected_receipt, Mapping)
        or persisted_receipt is None
        or projected_receipt.get("client_envelope_id")
        != persisted_receipt.get("client_envelope_id")
        or persisted_receipt.get("source_entity_id") != message_id
        or persisted_receipt.get("source_version") != message_version
        or persisted_receipt.get("source_payload_hash") != payload_hash
    ):
        return ContinuationDurabilityResult(
            False,
            "Portable sync receipt is missing or inconsistent; reconcile and retry.",
        )
    return ContinuationDurabilityResult(True, "portable_projection_durable")


def update_answer_prefill(
    db: CharactersRAGDB,
    *,
    conversation_id: str,
    pinned_prefill: str | None,
) -> bool:
    """Set or clear the pinned response prefill in conversation metadata.

    Merge-safe: re-parses the current ``metadata`` JSON and rewrites only
    its own key, preserving siblings such as ``active_dictionaries``
    (mirrors ``LocalChatDictionaryService._write_active_dictionaries``).
    Optimistic-lock conflicts (``ConflictError``) propagate to the caller.

    Returns:
        True when the write happened; False when the conversation does
        not exist.
    """
    record = db.get_conversation_by_id(str(conversation_id))
    if record is None:
        return False
    try:
        meta = json.loads(record.get("metadata") or "{}")
    except (TypeError, ValueError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    if pinned_prefill:
        meta[PINNED_PREFILL_METADATA_KEY] = pinned_prefill
    else:
        meta.pop(PINNED_PREFILL_METADATA_KEY, None)
    db.update_conversation(
        str(conversation_id),
        {"metadata": json.dumps(meta)},
        expected_version=record["version"],
    )
    return True


def replace_message_thinking(
    self: ConsoleChatStore,
    message_id: str,
    envelope: ThinkingEnvelope | None,
    *,
    validated: bool = False,
) -> ConsoleChatMessage:
    from .console_chat_store import (
        ConsoleThinkingCompatibilityError,
        require_thinking_persistence_support,
    )

    message = self._message_or_raise(message_id)
    if message.role is not ConsoleMessageRole.ASSISTANT:
        raise ValueError("Only assistant messages can own thinking.")
    if not message.thinking_actions_enabled:
        raise ConsoleThinkingCompatibilityError(
            "This conversation contains a newer thinking format; "
            "upgrade before regenerating it."
        )
    if not validated:
        # The dumper is the shared strict boundary; no provider-delta
        # plumbing belongs in this foundation seam. task-33081: callers
        # streaming envelopes straight from a live ThinkingCapture may
        # pass validated=True -- the capture enforces the same limits
        # incrementally per delta, and a full canonical round-trip of
        # the growing envelope here made reasoning streams quadratic.
        dump_thinking_blocks_json(envelope)
    if envelope is not None and any(
        not getattr(block, "prefill_replay_eligible", True) for block in envelope.blocks
    ):
        require_thinking_persistence_support(
            self.persistence,
            persistent=self.persistence is not None
            and not self.session_is_ephemeral(self.session_id_for_message(message_id)),
            may_emit_thinking=True,
            required_version=2,
        )
    message.thinking = envelope
    message.opaque_thinking_json = None
    message.thinking_warning = None
    if envelope is not None and envelope.blocks:
        # TASK-47851: a model seen thinking gets a reply budget to answer in.
        from .console_provider_support import note_reasoning_observed

        note_reasoning_observed(envelope.blocks[-1].provider, envelope.blocks[-1].model)
    # TASK-34958 review: live thinking envelopes mutate the rendered
    # transcript without any content chunk -- without this bump the
    # screen's tick gate would hold reasoning text at the ~3s forced
    # pass cadence during thinking-only phases.
    self._bump_display_revision_for_message(message.id)
    return self._snapshot(message)


def staged_reasoning_prefill_metadata(
    store: ConsoleChatStore,
    session: ConsoleChatSession,
    metadata: object,
    *,
    promotion: bool = False,
) -> tuple[str | None, int]:
    """Project an authored pin and its revision into the conversation's first write."""
    state = store._reasoning_prefill_states.get(session.id)
    revision = state.pinned_revision if state is not None else 0
    if state is None or not revision:
        return None, 0

    from .reasoning_prefill_persistence import (
        PrefillUnavailableError,
        merge_durable_prefill_metadata,
        supports_prefill_backend,
    )

    supported = (
        supports_prefill_backend(store.persistence, session.runtime_backend)
        if promotion
        else store.supports_reasoning_prefill_pin(session.id)
    )
    if not supported:
        raise PrefillUnavailableError("Reasoning prefill persistence is unavailable.")
    return merge_durable_prefill_metadata(metadata, state.pinned_value), revision
