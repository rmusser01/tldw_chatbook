"""Transactional persistence for Console dispatch recovery ownership."""

from __future__ import annotations

import dataclasses
import json
import re
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from os import PathLike
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY,
    CONSOLE_UNCONFIRMED_ACCEPTED_COPY,
    CONSOLE_UNCONFIRMED_STARTED_COPY,
    ConsoleDispatchRecoveryAction,
    ConsoleDispatchRecoveryActionId,
    ConsoleDispatchRecoveryKind,
    ConsoleDispatchRecoveryState,
    console_dispatch_recovery_from_checkpoint,
    console_dispatch_recovery_held_elsewhere,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleAssistantSettlement,
    ConsoleContinuationHandoff,
    ConsoleDispatchCheckpoint,
    ConsoleDispatchCheckpointState,
    ConsoleDispatchCheckpointValidationError,
    ConsoleDispatchOwnerExistsError,
    ConsoleDispatchReadResult,
    ConsoleDispatchResultStatus,
    ConsoleDispatchTransition,
    ConsoleDispatchWriteResult,
    ConsoleDurableTurnAcceptance,
    ConsolePendingReplyCheckpoint,
    dump_console_dispatch_reconstructability_json,
    dump_console_resolved_destination_json,
    dump_console_turn_library_authority_json,
    parse_console_dispatch_reconstructability_json,
    parse_console_resolved_destination_json,
    parse_console_turn_library_authority_json,
)
from tldw_chatbook.Backup_Recovery.models import _TraceReadBudget
from tldw_chatbook.Chat.console_transaction_contribution import (
    ConsoleExactNativeIdTransactionContribution,
    _scoped_console_transaction_writer,
)
from tldw_chatbook.Chat.conversation_local_marks_service import (
    ConversationLocalMarksService,
)
from tldw_chatbook.Chat.message_metadata import AgentChatStartMetadata, MessageMetadata
from tldw_chatbook.Provider_Contract.provider_continuation import (
    ContinuationValidationError,
    ContinuationConflictError,
    ContinuationRestoreTarget,
    validate_continuation_restore,
    dump_provider_continuation_json,
    parse_provider_continuation_json,
    read_provider_continuation_json,
)
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    ThinkingEnvelopeValidationError,
    dump_thinking_blocks_json,
    parse_thinking_blocks_json,
    read_thinking_blocks_json,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash
from tldw_chatbook.Utils.instance_lock import KeyedLivenessLocks
from tldw_chatbook.Video_Generation.video_metadata import VideoGenerationMetadata

_OWNER_SELECT = """
    SELECT checkpoint.assistant_message_id, checkpoint.user_message_id,
           checkpoint.conversation_id, checkpoint.schema_version,
           checkpoint.preparation_id, checkpoint.attempt_id, checkpoint.state,
           checkpoint.mixin_snapshot_schema_version,
           checkpoint.checkpoint_revision, checkpoint.user_message_version,
           checkpoint.assistant_message_version, checkpoint.origin,
           checkpoint.queue_entry_id, checkpoint.agent_chat_start_attempt_id, checkpoint.frozen_authority_json,
           checkpoint.resolved_destination_json,
           checkpoint.reconstructability_json,
           conversation.deleted AS conversation_deleted,
           user_message.conversation_id AS user_conversation_id,
           user_message.role AS user_role,
           user_message.content AS user_content,
           user_message.parent_message_id AS user_parent_message_id,
           user_message.metadata_json AS user_metadata_json,
           user_message.version AS current_user_version,
           user_message.deleted AS user_deleted,
           assistant_message.conversation_id AS assistant_conversation_id,
           assistant_message.role AS assistant_role,
           assistant_message.content AS assistant_content,
           assistant_message.version AS current_assistant_version,
           assistant_message.deleted AS assistant_deleted,
           assistant_message.assistant_generation_state AS assistant_state,
           assistant_message.provider_continuation_json AS provider_continuation_json,
           assistant_message.thinking_blocks_json AS thinking_blocks_json
      FROM console_dispatch_checkpoints AS checkpoint
      JOIN conversations AS conversation
        ON conversation.id = checkpoint.conversation_id
      LEFT JOIN messages AS user_message
        ON user_message.id = checkpoint.user_message_id
      LEFT JOIN messages AS assistant_message
        ON assistant_message.id = checkpoint.assistant_message_id
"""


def _admit_owner_read(cursor, budget, *, conversation_id=None, assistant_id=None):
    """Preadmit the fixed owner projection before encoded body materialization."""
    columns = (
        "checkpoint.assistant_message_id",
        "checkpoint.user_message_id",
        "checkpoint.conversation_id",
        "checkpoint.preparation_id",
        "checkpoint.attempt_id",
        "checkpoint.state",
        "checkpoint.origin",
        "checkpoint.queue_entry_id",
        "checkpoint.agent_chat_start_attempt_id",
        "checkpoint.frozen_authority_json",
        "checkpoint.resolved_destination_json",
        "checkpoint.reconstructability_json",
        "user_message.content",
        "user_message.metadata_json",
        "user_message.parent_message_id",
        "user_message.conversation_id",
        "user_message.role",
        "assistant_message.content",
        "assistant_message.conversation_id",
        "assistant_message.role",
        "assistant_message.assistant_generation_state",
        "assistant_message.provider_continuation_json",
        "assistant_message.thinking_blocks_json",
    )
    where, value = (
        ("checkpoint.assistant_message_id", assistant_id)
        if assistant_id is not None
        else ("checkpoint.conversation_id", conversation_id)
    )
    lengths = "+".join(
        "coalesce(length(CAST(" + column + " AS BLOB)),0)" for column in columns
    )
    count, size = cursor.execute(
        "SELECT count(*),coalesce(sum("
        + lengths
        + "),0) "
        + ("FROM" + _OWNER_SELECT.split("      FROM", 1)[1])
        + " WHERE "
        + where
        + "=?",
        (value,),
    ).fetchone()
    if count > 1:
        raise ValueError("invalid_checkpoint_owner")
    budget.container(count * 64)
    budget.reserve(size * 8)


def _admit_owner_json(row, budget):
    for column in (
        "frozen_authority_json",
        "resolved_destination_json",
        "reconstructability_json",
        "user_metadata_json",
        "provider_continuation_json",
        "thinking_blocks_json",
    ):
        raw = row[column]
        if raw is not None:
            budget.json(raw)


def _imported_checkpoint_projection(repository, row, imported, budget):
    """Return only the real current native Discard projection, never execution."""
    assistant = row["assistant_message_id"]
    stamp = imported["checkpoint"].get(assistant)
    if stamp is None or imported["message"].get(row["user_message_id"]) != stamp:
        return repository._quarantined(
            row["conversation_id"], assistant, "invalid_imported_checkpoint"
        )
    _admit_owner_json(row, budget)
    checkpoint, error = repository._checkpoint_from_row(row)
    if checkpoint is None:
        return repository._quarantined(
            row["conversation_id"], assistant, error or "invalid_checkpoint"
        )
    return ConsoleDispatchRecoveryState(
        kind=ConsoleDispatchRecoveryKind.QUARANTINED,
        assistant_message_id=assistant,
        conversation_id=row["conversation_id"],
        visible_copy="Imported response recovery cannot run. Discard it before sending a new message.",
        actions=(
            ConsoleDispatchRecoveryAction(
                ConsoleDispatchRecoveryActionId.DISCARD, "Discard", True
            ),
        ),
        error_code="imported_history",
        checkpoint=checkpoint,
        queue_entry_id=None,
        preparation_id=None,
    )


_ACTIVE_OWNER_SELECT = """
    WITH RECURSIVE active_path(message_id, parent_message_id) AS (
        SELECT active_message.id, active_message.parent_message_id
          FROM conversations AS active_conversation
          JOIN messages AS active_message
            ON active_message.id = active_conversation.active_leaf_message_id
           AND active_message.conversation_id = active_conversation.id
         WHERE active_conversation.id = ?
           AND active_conversation.deleted = 0
        UNION
        SELECT parent.id, parent.parent_message_id
          FROM messages AS parent
          JOIN active_path AS child
            ON child.parent_message_id = parent.id
         WHERE parent.conversation_id = ?
    )
"""

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}\Z")


class _ReconcileWriteNeeded:
    """Sentinel: the read-only reconcile pass found write-requiring work."""


_RECONCILE_WRITE_NEEDED = _ReconcileWriteNeeded()


class ConsoleDispatchRepository:
    """Own accepted insert, recovery validation, CAS, settlement, and handoff."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self.db = db
        self.local_marks = ConversationLocalMarksService(db)

    def insert_with_messages(
        self,
        cursor: sqlite3.Cursor,
        acceptance: ConsoleDurableTurnAcceptance,
    ) -> ConsoleDispatchCheckpoint:
        """Insert one USER, assistant owner, and accepted checkpoint."""
        from tldw_chatbook.DB.mobile_consolidation_receipts import _imported_chat_records

        self._validate_acceptance(acceptance)
        if (
            acceptance.continuation_receipt is not None
            or acceptance.machine_followup_receipt is not None
        ):
            imported = _imported_chat_records(cursor.connection, _TraceReadBudget())
            if acceptance.parent_message_id in imported["message"]:
                raise ConsoleDispatchCheckpointValidationError(
                    "Imported follow-up parent cannot authorize current work."
                )
        conversation = cursor.execute(
            "SELECT deleted FROM conversations WHERE id = ?",
            (acceptance.conversation_id,),
        ).fetchone()
        if conversation is None or conversation["deleted"]:
            raise ConsoleDispatchCheckpointValidationError(
                "Conversation is missing or deleted."
            )
        existing_rows = cursor.execute(
            _OWNER_SELECT + " WHERE checkpoint.conversation_id = ?",
            (acceptance.conversation_id,),
        ).fetchall()
        if existing_rows and acceptance.origin == "agent_chat_start":
            checkpoint, error = self._checkpoint_from_row(existing_rows[0])
            metadata = MessageMetadata.from_json(existing_rows[0]["user_metadata_json"])
            if (
                len(existing_rows) == 1
                and checkpoint is not None
                and error is None
                and checkpoint.agent_chat_start_attempt_id
                == acceptance.agent_chat_start_attempt_id
                and checkpoint.user_message_id == acceptance.user_message_id
                and checkpoint.assistant_message_id == acceptance.assistant_message_id
                and checkpoint.preparation_id == acceptance.preparation_id
                and checkpoint.attempt_id == acceptance.attempt_id
                and metadata is not None
                and metadata.agent_chat_start == acceptance.agent_chat_start
                and existing_rows[0]["user_content"] == acceptance.user_content
                and existing_rows[0]["user_parent_message_id"]
                == acceptance.parent_message_id
                and checkpoint.frozen_authority == acceptance.frozen_authority
                and checkpoint.resolved_destination == acceptance.resolved_destination
                and checkpoint.reconstructability == acceptance.reconstructability
            ):
                return checkpoint
        if existing_rows:
            raise RuntimeError(
                "Conversation already has an active dispatch checkpoint."
            )
        if acceptance.parent_message_id is not None:
            parent = cursor.execute(
                "SELECT conversation_id, deleted FROM messages WHERE id = ?",
                (acceptance.parent_message_id,),
            ).fetchone()
            if (
                parent is None
                or parent["deleted"]
                or parent["conversation_id"] != acceptance.conversation_id
            ):
                raise ConsoleDispatchCheckpointValidationError(
                    "Parent message is unavailable."
                )
        receipt = acceptance.continuation_receipt
        if receipt is not None:
            from tldw_chatbook.Agents.hooks_v2.continuations import ContinuationReceipt

            if (
                type(receipt) is not ContinuationReceipt
                or receipt.initiator != "hook_continuation"
                or acceptance.origin != "queued"
                or type(receipt.admitted_turns) is not int
                or not 1 <= receipt.admitted_turns <= 3
                or any(
                    type(value) is not str or not value or len(value) > 256
                    for value in (
                        receipt.parent_turn_id,
                        receipt.stop_event_id,
                        receipt.parent_assistant_message_id,
                        receipt.chain_id,
                    )
                )
                or receipt.parent_assistant_message_id != acceptance.parent_message_id
            ):
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid continuation receipt."
                )
            parent = cursor.execute(
                "SELECT role FROM messages WHERE id = ? AND conversation_id = ? AND deleted = 0",
                (receipt.parent_assistant_message_id, acceptance.conversation_id),
            ).fetchone()
            if parent is None or parent["role"] != "assistant":
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid continuation parent."
                )
            cursor.execute(
                "INSERT INTO console_hook_continuation_receipts "
                "(parent_turn_id, stop_event_id, conversation_id, parent_assistant_message_id, "
                "assistant_message_id, chain_id, admitted_turns, initiator) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    receipt.parent_turn_id,
                    receipt.stop_event_id,
                    acceptance.conversation_id,
                    receipt.parent_assistant_message_id,
                    acceptance.assistant_message_id,
                    receipt.chain_id,
                    receipt.admitted_turns,
                    receipt.initiator,
                ),
            )
        machine = acceptance.machine_followup_receipt
        if machine is not None:
            from tldw_chatbook.Chat.response_rules.corrections import (
                MachineFollowupReceipt,
            )

            if type(machine) is not MachineFollowupReceipt:
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid machine receipt."
                )
            machine.__post_init__()
            parent = cursor.execute(
                "SELECT sender,version FROM messages WHERE id=? AND conversation_id=? AND deleted=0",
                (machine.parent_assistant_message_id, acceptance.conversation_id),
            ).fetchone()
            if (
                acceptance.origin != "queued"
                or not acceptance.queue_entry_id
                or machine.parent_assistant_message_id != acceptance.parent_message_id
                or parent is None
                or parent[0] != "assistant"
                or (
                    machine.source_message_version is not None
                    and machine.source_message_version != parent[1]
                )
            ):
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid machine parent."
                )
            if "hook" in machine.contributors and receipt is None:
                raise ConsoleDispatchCheckpointValidationError("Missing genuine hook receipt.")
            if receipt is not None and (
                "hook" not in machine.contributors
                or receipt.parent_turn_id != machine.parent_turn_id
                or receipt.admitted_turns != machine.admitted_turns
                or receipt.chain_id != machine.chain_id
            ):
                raise ConsoleDispatchCheckpointValidationError(
                    "Mismatched machine lineage."
                )
            previous = cursor.execute(
                "SELECT admitted_turns,native_turns FROM console_machine_followup_receipts WHERE chain_id=? AND conversation_id=? ORDER BY admitted_turns DESC LIMIT 1",
                (machine.chain_id, acceptance.conversation_id),
            ).fetchone()
            shared, native_count = (previous[0], previous[1]) if previous else (0, 0)
            if (
                machine.admitted_turns != shared + 1
                or machine.native_turns
                != native_count + int("native" in machine.contributors)
            ):
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid machine counters."
                )
            cursor.execute(
                "INSERT INTO console_machine_followup_receipts VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    machine.operation_id,
                    machine.parent_turn_id,
                    machine.settlement_id,
                    acceptance.conversation_id,
                    machine.parent_assistant_message_id,
                    acceptance.assistant_message_id,
                    machine.chain_id,
                    machine.admitted_turns,
                    machine.native_turns,
                    json.dumps(machine.contributors, separators=(",", ":")),
                ),
            )
        attachments = self._validated_attachments(acceptance)
        first_attachment = next(
            (row for row in attachments if row[0] == 0),
            None,
        )
        now = self.db._get_current_utc_timestamp_iso()

        cursor.execute(
            """
            INSERT INTO messages (
                id, conversation_id, parent_message_id, sender, content,
                image_data, image_mime_type, attachment_display_name, timestamp, ranking,
                last_modified, client_id, version, deleted, role,
                usage_json, metadata_json, provider_continuation_json,
                assistant_generation_state
            ) VALUES (?, ?, ?, 'user', ?, ?, ?, ?, ?, NULL,
                      ?, ?, 1, 0, 'user', NULL, ?, NULL, NULL)
            """,
            (
                acceptance.user_message_id,
                acceptance.conversation_id,
                acceptance.parent_message_id,
                acceptance.user_content,
                first_attachment[1] if first_attachment is not None else None,
                first_attachment[2] if first_attachment is not None else None,
                first_attachment[3] or None if first_attachment is not None else None,
                now,
                now,
                self.db.client_id,
                (
                    MessageMetadata(
                        origin="agent_chat_start",
                        agent_chat_start=acceptance.agent_chat_start,
                    ).to_json()
                    if acceptance.origin == "agent_chat_start"
                    else json.dumps(
                        {
                            "origin": "hook",
                            "initiator": "hook_continuation",
                            "parent_turn_id": receipt.parent_turn_id,
                            "stop_event_id": receipt.stop_event_id,
                        }
                    )
                    if receipt
                    else (
                        MessageMetadata(root_fork=True).to_json()
                        if acceptance.user_root_fork
                        else None
                    )
                ),
            ),
        )
        cursor.executemany(
            """
            INSERT INTO message_attachments (
                message_id, position, data, mime_type, display_name
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [(acceptance.user_message_id, *row) for row in attachments if row[0] >= 1],
        )
        self.db._ensure_initial_semantic_revision(
            cursor,
            message_id=acceptance.user_message_id,
            creation_reason="durable_turn_user_create",
        )
        cursor.execute(
            """
            INSERT INTO messages (
                id, conversation_id, parent_message_id, sender, content,
                image_data, image_mime_type, timestamp, ranking,
                last_modified, client_id, version, deleted, role,
                usage_json, metadata_json, provider_continuation_json,
                assistant_generation_state
            ) VALUES (?, ?, ?, 'assistant', '', NULL, NULL, ?, NULL,
                      ?, ?, 1, 0, 'assistant', NULL, NULL, NULL,
                      'accepted')
            """,
            (
                acceptance.assistant_message_id,
                acceptance.conversation_id,
                acceptance.user_message_id,
                now,
                now,
                self.db.client_id,
            ),
        )
        self.db._ensure_initial_semantic_revision(
            cursor,
            message_id=acceptance.assistant_message_id,
            creation_reason="durable_turn_assistant_create",
        )
        updated_leaf = cursor.execute(
            """
            UPDATE conversations
               SET active_leaf_message_id = ?,
                   active_leaf_before_message_id = NULL
             WHERE id = ? AND deleted = 0
            """,
            (acceptance.assistant_message_id, acceptance.conversation_id),
        )
        if updated_leaf.rowcount != 1:
            raise sqlite3.IntegrityError(
                "Conversation became unavailable during acceptance."
            )
        authority_json = dump_console_turn_library_authority_json(
            acceptance.frozen_authority
        )
        destination_json = dump_console_resolved_destination_json(
            acceptance.resolved_destination
        )
        reconstructability_json = dump_console_dispatch_reconstructability_json(
            acceptance.reconstructability
        )
        cursor.execute(
            """
            INSERT INTO console_dispatch_checkpoints (
                assistant_message_id, user_message_id, conversation_id,
                schema_version, preparation_id, attempt_id, state,
                checkpoint_revision, user_message_version,
                assistant_message_version, origin, queue_entry_id, agent_chat_start_attempt_id,
                frozen_authority_json, resolved_destination_json,
                reconstructability_json, created_at, updated_at
            ) VALUES (?, ?, ?, 1, ?, ?, 'accepted', 1, 1, 1, ?, ?, ?, ?, ?, ?,
                      CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            """,
            (
                acceptance.assistant_message_id,
                acceptance.user_message_id,
                acceptance.conversation_id,
                acceptance.preparation_id,
                acceptance.attempt_id,
                acceptance.origin,
                acceptance.queue_entry_id,
                acceptance.agent_chat_start_attempt_id,
                authority_json,
                destination_json,
                reconstructability_json,
            ),
        )
        self.db._advance_semantic_graph_epoch(cursor)
        message_ids: Mapping[str, str] = {
            "user": acceptance.user_message_id,
            "assistant": acceptance.assistant_message_id,
        }
        with _scoped_console_transaction_writer(
            cursor,
            acceptance.conversation_id,
        ) as writer:
            for contribution in acceptance.contributions:
                if isinstance(
                    contribution, ConsoleExactNativeIdTransactionContribution
                ):
                    # Fresh acceptance persists the staged native owner IDs unchanged.
                    contribution.write_exact(
                        writer=writer,
                        conversation_id=acceptance.conversation_id,
                        native_message_ids={
                            acceptance.user_message_id: acceptance.user_message_id,
                            acceptance.assistant_message_id: acceptance.assistant_message_id,
                        },
                    )
                else:
                    contribution.write(
                        writer=writer,
                        conversation_id=acceptance.conversation_id,
                        message_ids=message_ids,
                    )
        row = cursor.execute(
            _OWNER_SELECT + " WHERE checkpoint.assistant_message_id = ?",
            (acceptance.assistant_message_id,),
        ).fetchone()
        if row is None:
            raise sqlite3.DatabaseError("Accepted checkpoint was not readable.")
        checkpoint, error_code = self._checkpoint_from_row(row)
        if checkpoint is None:
            raise ConsoleDispatchCheckpointValidationError(
                error_code or "Accepted checkpoint is invalid."
            )
        return checkpoint

    def insert_pending_reply_checkpoint(
        self,
        cursor: sqlite3.Cursor,
        *,
        conversation_id: str,
        assistant_message_id: str,
        user_message_id: str,
        pending: ConsolePendingReplyCheckpoint,
    ) -> None:
        """Give a just-saved pre-provider reply row its ``accepted`` owner.

        TASK-33621.195: the caller's transaction has created the empty
        ``accepted`` reply row; this checkpoint makes it this device's own
        recovery owner, so a crash reopens it with Retry or Discard and the
        existing compare-and-swap guards its dispatch. One owner per
        conversation, as for a normal send.
        """
        if (
            not isinstance(pending, ConsolePendingReplyCheckpoint)
            or not all(
                self._valid_identifier(value)
                for value in (
                    conversation_id,
                    assistant_message_id,
                    user_message_id,
                    pending.preparation_id,
                    pending.attempt_id,
                )
            )
            or pending.attempt_id != pending.frozen_authority.attempt_id
            or assistant_message_id == user_message_id
        ):
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid pending reply checkpoint."
            )
        if cursor.execute(
            "SELECT 1 FROM console_dispatch_checkpoints WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone():
            raise ConsoleDispatchOwnerExistsError(
                "Conversation already has an active dispatch checkpoint."
            )
        rows = {
            row["id"]: row
            for row in cursor.execute(
                "SELECT id, conversation_id, role, deleted, version, "
                "assistant_generation_state FROM messages WHERE id IN (?, ?)",
                (user_message_id, assistant_message_id),
            ).fetchall()
        }
        user, assistant = rows.get(user_message_id), rows.get(assistant_message_id)
        if (
            user is None
            or assistant is None
            or user["role"] != "user"
            or assistant["role"] != "assistant"
            or user["deleted"]
            or assistant["deleted"]
            or {user["conversation_id"], assistant["conversation_id"]}
            != {conversation_id}
            or assistant["assistant_generation_state"] != "accepted"
        ):
            raise ConsoleDispatchCheckpointValidationError(
                "Pending reply owners are unavailable."
            )
        cursor.execute(
            """
            INSERT INTO console_dispatch_checkpoints (
                assistant_message_id, user_message_id, conversation_id,
                schema_version, preparation_id, attempt_id, state,
                checkpoint_revision, user_message_version,
                assistant_message_version, origin, queue_entry_id,
                agent_chat_start_attempt_id, frozen_authority_json,
                resolved_destination_json, reconstructability_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, 1, ?, ?, 'accepted', 1, ?, ?, 'manual', NULL, NULL,
                      ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            """,
            (
                assistant_message_id,
                user_message_id,
                conversation_id,
                pending.preparation_id,
                pending.attempt_id,
                user["version"],
                assistant["version"],
                dump_console_turn_library_authority_json(pending.frozen_authority),
                dump_console_resolved_destination_json(pending.resolved_destination),
                dump_console_dispatch_reconstructability_json(
                    pending.reconstructability
                ),
            ),
        )
        self.db._advance_semantic_graph_epoch(cursor)

    def pending_reply_checkpoint(
        self, cursor: sqlite3.Cursor, assistant_message_id: str
    ) -> ConsoleDispatchCheckpoint:
        """Read back the validated owner a pending reply was saved with."""
        row = self._owner_by_assistant(cursor, assistant_message_id)
        checkpoint, error_code = (
            self._checkpoint_from_row(row) if row is not None else (None, None)
        )
        if checkpoint is None:
            raise ConsoleDispatchCheckpointValidationError(
                error_code or "Pending reply checkpoint is unavailable."
            )
        return checkpoint

    def retire_pending_reply_checkpoint(self, assistant_message_id: str) -> bool:
        """Delete a refused reply's never-dispatched owner before its row goes."""
        with self.db.transaction(immediate=True) as cursor:
            deleted = cursor.execute(
                "DELETE FROM console_dispatch_checkpoints "
                "WHERE assistant_message_id = ? AND state = 'accepted'",
                (assistant_message_id,),
            ).rowcount
            if deleted:
                self.db._advance_semantic_graph_epoch(cursor)
        return bool(deleted)

    def admitted_trace_revision_ids(self, cursor: sqlite3.Cursor) -> tuple[str, ...]:
        """Read current provenance roots owned by valid durable admissions.

        The caller holds the collector's mark transaction. Reuse dispatch's
        exact payload/version validation; a recovery-shaped or off-path row
        does not acquire retention authority. Reservation later takes over
        through the trace call graph, and settlement releases this root.
        """
        revisions: list[str] = []
        conversations = cursor.execute(
            "SELECT DISTINCT conversation_id FROM console_dispatch_checkpoints"
        ).fetchall()
        for (conversation_id,) in conversations:
            result = self.read_for_session(str(conversation_id))
            checkpoint = result.checkpoint
            if checkpoint is None:
                continue
            parent = cursor.execute(
                "SELECT parent_message_id FROM messages WHERE id = ?",
                (checkpoint.assistant_message_id,),
            ).fetchone()
            if parent is None or parent[0] != checkpoint.user_message_id:
                continue
            rows = cursor.execute(
                """WITH RECURSIVE admitted_path(message_id, parent_message_id) AS (
                       SELECT id, parent_message_id FROM messages
                        WHERE id = ? AND conversation_id = ? AND deleted = 0
                       UNION
                       SELECT parent.id, parent.parent_message_id FROM messages AS parent
                         JOIN admitted_path AS child ON parent.id = child.parent_message_id
                        WHERE parent.conversation_id = ? AND parent.deleted = 0
                   ) SELECT revision.revision_id
                       FROM console_trace_semantic_revisions AS revision
                       JOIN admitted_path AS message
                         ON revision.live_message_id = message.message_id
                      WHERE revision.source_conversation_id = ?
                        AND revision.source_message_id = message.message_id
                        AND revision.live_locator_retired_at IS NULL""",
                (checkpoint.assistant_message_id, conversation_id,
                 conversation_id, conversation_id),
            ).fetchall()
            revisions.extend(str(row[0]) for row in rows)
        return tuple(revisions)

    def read_for_session(self, conversation_id: str) -> ConsoleDispatchReadResult:
        """Read and validate at most one active-path recovery owner."""
        from tldw_chatbook.DB.mobile_consolidation_receipts import _imported_chat_records

        if type(conversation_id) is not str or not conversation_id.strip():
            return ConsoleDispatchReadResult(
                ConsoleDispatchResultStatus.NOT_FOUND,
                None,
            )
        try:
            budget = _TraceReadBudget()
            with self.db.transaction() as cursor:
                imported = _imported_chat_records(cursor.connection, budget)
                _admit_owner_read(cursor, budget, conversation_id=conversation_id)
                rows = cursor.execute(
                    _ACTIVE_OWNER_SELECT
                    + _OWNER_SELECT
                    + " JOIN active_path ON active_path.message_id = checkpoint.assistant_message_id WHERE checkpoint.conversation_id = ?",
                    (conversation_id, conversation_id, conversation_id),
                ).fetchall()
                if rows and rows[0]["assistant_message_id"] in imported["message"]:
                    return ConsoleDispatchReadResult(
                        ConsoleDispatchResultStatus.QUARANTINED,
                        None,
                        "imported_history",
                    )
                for row in rows:
                    _admit_owner_json(row, budget)
        except (sqlite3.Error, ValueError, RuntimeError):
            return ConsoleDispatchReadResult(
                ConsoleDispatchResultStatus.QUARANTINED, None, "checkpoint_read_error"
            )
        if not rows:
            return ConsoleDispatchReadResult(
                ConsoleDispatchResultStatus.NOT_FOUND,
                None,
            )
        if len(rows) != 1:
            return ConsoleDispatchReadResult(
                ConsoleDispatchResultStatus.QUARANTINED,
                None,
                "duplicate_active_path_owner",
            )
        checkpoint, error_code = self._checkpoint_from_row(rows[0])
        if checkpoint is None:
            return ConsoleDispatchReadResult(
                ConsoleDispatchResultStatus.QUARANTINED,
                None,
                error_code or "invalid_checkpoint",
            )
        return ConsoleDispatchReadResult(
            ConsoleDispatchResultStatus.COMMITTED,
            checkpoint,
        )

    def reconcile_for_session(
        self, conversation_id: str
    ) -> ConsoleDispatchRecoveryState | None:
        """Reconcile one active dispatch/continuation owner before queue wake.

        The checkpoint table remains device-local.  With no local checkpoint,
        ``accepted``/``dispatch_started`` values -- synchronized, imported, or
        this device's own wake or goal reply row -- are therefore inert
        facts, never replay authority.
        """

        if type(conversation_id) is not str or not conversation_id.strip():
            return None
        try:
            # TASK-22205: most reconciles have nothing to write (no
            # checkpoint at all, or a still-valid owner), so the first pass
            # is a plain read transaction that never issues a write
            # statement — it must not queue on the 15 s write-lock busy
            # timeout just to read recovery state. Only when the read pass
            # finds write-requiring work does a SECOND, fresh
            # ``BEGIN IMMEDIATE`` transaction re-run the full logic from
            # scratch (re-reading inside the write lock). The read pass
            # never upgrades in place: a DEFERRED read-then-write hits
            # SQLite's non-retryable snapshot-upgrade deadlock under
            # concurrent writers (the recorded task-21100 wave-1 lesson).
            budget = _TraceReadBudget()
            outcome = self._reconcile_pass(
                conversation_id, allow_writes=False, _read_budget=budget
            )
            if not isinstance(outcome, _ReconcileWriteNeeded):
                return outcome
            outcome = self._reconcile_pass(
                conversation_id, allow_writes=True, _read_budget=budget
            )
            if isinstance(outcome, _ReconcileWriteNeeded):  # pragma: no cover
                raise sqlite3.IntegrityError("Reconcile write pass refused to write.")
            return outcome
        except (sqlite3.Error, ValueError, RuntimeError):
            return self._quarantined(
                conversation_id,
                "",
                "checkpoint_reconcile_error",
            )

    def _reconcile_pass(
        self,
        conversation_id: str,
        *,
        allow_writes: bool,
        _read_budget: _TraceReadBudget,
    ) -> "ConsoleDispatchRecoveryState | None | _ReconcileWriteNeeded":
        """Run one reconcile pass; read passes may report write-needed."""
        from tldw_chatbook.DB.mobile_consolidation_receipts import _imported_chat_records


        with self.db.transaction(immediate=allow_writes) as cursor:
            imported = _imported_chat_records(cursor.connection, _read_budget)
            _admit_owner_read(cursor, _read_budget, conversation_id=conversation_id)
            rows = cursor.execute(
                _OWNER_SELECT + " WHERE checkpoint.conversation_id = ?",
                (conversation_id,),
            ).fetchall()
            if len(rows) > 1:
                return self._quarantined(
                    conversation_id,
                    "",
                    "duplicate_active_path_owner",
                )
            if rows:
                if rows[0]["assistant_message_id"] in imported["message"]:
                    return _imported_checkpoint_projection(
                        self, rows[0], imported, _read_budget
                    )
                _admit_owner_json(rows[0], _read_budget)
                return self._reconcile_checkpoint_row(
                    cursor,
                    conversation_id,
                    rows[0],
                    allow_writes=allow_writes,
                    _read_budget=_read_budget,
                )
            return self._reconcile_checkpoint_free_owner(
                cursor,
                conversation_id,
                _read_budget=_read_budget,
            )

    def _reconcile_checkpoint_row(
        self,
        cursor: sqlite3.Cursor,
        conversation_id: str,
        row: sqlite3.Row,
        *,
        allow_writes: bool = True,
        _read_budget: _TraceReadBudget | None = None,
    ) -> "ConsoleDispatchRecoveryState | None | _ReconcileWriteNeeded":
        if _read_budget is None:
            _read_budget = _TraceReadBudget()
        assistant_id = str(row["assistant_message_id"] or "")
        if not allow_writes or not assistant_id:
            return self._reconcile_checkpoint_row_uncoordinated(
                cursor,
                conversation_id,
                row,
                allow_writes=allow_writes,
                _read_budget=_read_budget,
            )
        return self.db.coordinate_semantic_mutation(
            cursor,
            message_id=assistant_id,
            creation_reason="dispatch_reconcile",
            mutate=lambda mutation_cursor: self._reconcile_checkpoint_row_uncoordinated(
                mutation_cursor,
                conversation_id,
                row,
                allow_writes=allow_writes,
                _read_budget=_read_budget,
            ),
        )

    def _reconcile_checkpoint_row_uncoordinated(
        self,
        cursor: sqlite3.Cursor,
        conversation_id: str,
        row: sqlite3.Row,
        *,
        allow_writes: bool = True,
        _read_budget: _TraceReadBudget | None = None,
    ) -> "ConsoleDispatchRecoveryState | None | _ReconcileWriteNeeded":
        if _read_budget is None:
            _read_budget = _TraceReadBudget()
        assistant_id = str(row["assistant_message_id"] or "")
        if not self._valid_reconcile_pair(row):
            return self._quarantined(
                conversation_id,
                assistant_id,
                "invalid_checkpoint_owner",
            )
        active_ids = self._active_path_ids(cursor, conversation_id)
        if assistant_id not in active_ids:
            return self._reconcile_stranded_checkpoint(
                cursor,
                conversation_id,
                row,
                allow_writes=allow_writes,
                _read_budget=_read_budget,
            )

        continuation = read_provider_continuation_json(
            row["provider_continuation_json"]
        )
        if continuation.checkpoint is not None:
            if continuation.checkpoint.state != "active":
                return self._quarantined(
                    conversation_id,
                    assistant_id,
                    "invalid_continuation",
                )
            if not allow_writes:
                return _RECONCILE_WRITE_NEEDED
            next_version = int(row["current_assistant_version"]) + 1
            now = self.db._get_current_utc_timestamp_iso()
            updated = cursor.execute(
                """
                UPDATE messages
                   SET assistant_generation_state = 'continuation_active',
                       version = ?, last_modified = ?, client_id = ?
                 WHERE id = ? AND conversation_id = ? AND role = 'assistant'
                   AND assistant_generation_state IS ? AND version = ?
                   AND deleted = 0 AND provider_continuation_json = ?
                """,
                (
                    next_version,
                    now,
                    self.db.client_id,
                    assistant_id,
                    conversation_id,
                    row["assistant_state"],
                    row["current_assistant_version"],
                    row["provider_continuation_json"],
                ),
            )
            if updated.rowcount != 1:
                raise sqlite3.IntegrityError("Continuation precedence message CAS failed.")
            self._delete_exact_checkpoint(cursor, row)
            return ConsoleDispatchRecoveryState(
                kind=ConsoleDispatchRecoveryKind.CONTINUATION,
                assistant_message_id=assistant_id,
                conversation_id=conversation_id,
                visible_copy="Response continuation is pending.",
                actions=(),
            )

        assistant_state = row["assistant_state"]
        if assistant_state in {"complete", "stopped", "failed", "discarded"}:
            if not allow_writes:
                return _RECONCILE_WRITE_NEEDED
            self._delete_exact_checkpoint(cursor, row)
            return None
        if (
            row["current_assistant_version"] != row["assistant_message_version"]
            or assistant_state != row["state"]
        ):
            return self._quarantined(
                conversation_id,
                assistant_id,
                "invalid_checkpoint_owner",
            )
        checkpoint, error_code = self._checkpoint_from_row(row)
        if checkpoint is None:
            return self._quarantined(
                conversation_id,
                assistant_id,
                error_code or "invalid_checkpoint",
            )
        return console_dispatch_recovery_from_checkpoint(checkpoint)

    def _reconcile_stranded_checkpoint(
        self,
        cursor: sqlite3.Cursor,
        conversation_id: str,
        row: sqlite3.Row,
        *,
        allow_writes: bool,
        _read_budget: _TraceReadBudget | None = None,
    ) -> "ConsoleDispatchRecoveryState | _ReconcileWriteNeeded":
        """Restore a proven pending turn stranded by an older cursor writer.

        This repairs only the local view pointer, never the checkpoint or its
        authority. No request is dispatched; ordinary explicit recovery follows.
        """
        assistant_id = str(row["assistant_message_id"])
        checkpoint, error_code = self._checkpoint_from_row(row)
        if checkpoint is None:
            return self._quarantined(
                conversation_id, assistant_id, error_code or "invalid_checkpoint"
            )
        # Do not select a different branch over another unresolved owner.
        if (
            self._reconcile_checkpoint_free_owner(
                cursor, conversation_id, _read_budget=_read_budget
            )
            is not None
        ):
            return self._quarantined(
                conversation_id, assistant_id, "duplicate_active_path_owner"
            )
        seen: set[str] = set()
        current: str | None = assistant_id
        while current is not None:
            if current in seen:
                return self._quarantined(
                    conversation_id, assistant_id, "invalid_checkpoint_ancestry"
                )
            seen.add(current)
            ancestor = cursor.execute(
                "SELECT parent_message_id, provider_continuation_json, assistant_generation_state "
                "FROM messages WHERE id = ? AND conversation_id = ? AND deleted = 0",
                (current, conversation_id),
            ).fetchone()
            if ancestor is None or (
                current == assistant_id
                and ancestor["parent_message_id"] != checkpoint.user_message_id
            ):
                return self._quarantined(
                    conversation_id, assistant_id, "invalid_checkpoint_ancestry"
                )
            if current != assistant_id:
                continuation = read_provider_continuation_json(
                    ancestor["provider_continuation_json"]
                )
                if ancestor["assistant_generation_state"] in {
                    "accepted",
                    "dispatch_started",
                    "continuation_active",
                } or (
                    ancestor["provider_continuation_json"] is not None
                    and (
                        continuation.checkpoint is None
                        or continuation.checkpoint.state != "complete"
                    )
                ):
                    return self._quarantined(
                        conversation_id, assistant_id, "invalid_checkpoint_ancestry"
                    )
            current = ancestor["parent_message_id"]
        if not allow_writes:
            return _RECONCILE_WRITE_NEEDED
        cursor.execute(
            "UPDATE conversations SET active_leaf_message_id = ?, active_leaf_before_message_id = NULL "
            "WHERE id = ? AND deleted = 0",
            (assistant_id, conversation_id),
        )
        return console_dispatch_recovery_from_checkpoint(checkpoint)

    def _reconcile_checkpoint_free_owner(
        self,
        cursor: sqlite3.Cursor,
        conversation_id: str,
        *,
        _read_budget: _TraceReadBudget | None = None,
    ) -> ConsoleDispatchRecoveryState | None:
        from tldw_chatbook.DB.mobile_consolidation_receipts import _imported_chat_records

        budget = _read_budget if _read_budget is not None else _TraceReadBudget()
        imported = _imported_chat_records(cursor.connection, budget)
        columns = (
            "message.id",
            "message.conversation_id",
            "message.role",
            "message.deleted",
            "message.assistant_generation_state",
            "message.provider_continuation_json",
            "conversation.active_leaf_message_id",
        )
        relation = """
              FROM active_path
              JOIN messages AS message ON message.id = active_path.message_id
              JOIN conversations AS conversation ON conversation.id = message.conversation_id
             WHERE conversation.id = ? AND conversation.deleted = 0
        """
        parameters = (conversation_id, conversation_id, conversation_id)
        lengths = "+".join(
            "coalesce(length(CAST(" + column + " AS BLOB)),0)" for column in columns
        )
        count, size = cursor.execute(
            _ACTIVE_OWNER_SELECT
            + " SELECT count(*),coalesce(sum("
            + lengths
            + "),0) "
            + relation,
            parameters,
        ).fetchone()
        budget.container(count * 12)
        budget.reserve(size * 8)
        query = cursor.execute(
            _ACTIVE_OWNER_SELECT + " SELECT " + ",".join(columns) + relation, parameters
        )
        rows = []
        while page := query.fetchmany(100):
            rows.extend(page)
        if not rows:
            return None
        valid_owners: list[sqlite3.Row] = []
        invalid_owner: tuple[sqlite3.Row, str] | None = None
        for candidate in rows:
            if (
                candidate["conversation_id"] != conversation_id
                or candidate["role"] != "assistant"
                or candidate["deleted"] != 0
            ):
                continue
            private_json = candidate["provider_continuation_json"]
            if private_json is not None:
                budget.json(private_json)
            continuation = read_provider_continuation_json(private_json)
            if candidate["id"] in imported["message"] and (
                candidate["assistant_generation_state"]
                in {"accepted", "dispatch_started", "continuation_active"}
                or (
                    private_json is not None
                    and not (
                        continuation.checkpoint is not None
                        and continuation.checkpoint.state == "complete"
                        and candidate["assistant_generation_state"] == "complete"
                    )
                )
            ):
                return self._quarantined(
                    conversation_id, str(candidate["id"]), "imported_history"
                )
            if continuation.checkpoint is not None:
                if continuation.checkpoint.state == "active":
                    valid_owners.append(candidate)
                elif (
                    continuation.checkpoint.state == "complete"
                    and candidate["assistant_generation_state"] == "complete"
                ):
                    continue
                elif invalid_owner is None:
                    invalid_owner = (candidate, "invalid_continuation")
                continue
            if candidate["assistant_generation_state"] == "continuation_active":
                if invalid_owner is None:
                    invalid_owner = (candidate, "orphan_continuation")
            elif private_json is not None and invalid_owner is None:
                invalid_owner = (candidate, "invalid_continuation")

        if len(valid_owners) > 1:
            return self._quarantined(
                conversation_id,
                "",
                "duplicate_active_path_owner",
            )
        if invalid_owner is not None:
            candidate, error_code = invalid_owner
            return self._quarantined(
                conversation_id,
                str(candidate["id"]),
                error_code,
            )
        if valid_owners:
            owner = valid_owners[0]
            return ConsoleDispatchRecoveryState(
                kind=ConsoleDispatchRecoveryKind.CONTINUATION,
                assistant_message_id=str(owner["id"]),
                conversation_id=conversation_id,
                visible_copy="Response continuation is pending.",
                actions=(),
            )

        row = next(
            (
                candidate
                for candidate in rows
                if candidate["id"] == candidate["active_leaf_message_id"]
            ),
            None,
        )
        if row is None or row["role"] != "assistant" or row["deleted"] != 0:
            return None
        assistant_id = str(row["id"])
        state = row["assistant_generation_state"]
        # TASK-33621.30 (owner decision 2026-11-23): without a checkpoint the
        # row cannot say who sent it -- a synced or imported turn, or since
        # TASK-33621.195 only this device's wake or goal reply row -- nor
        # whether it reached the provider. The copy names no device, and the
        # owner stays inert: no exact replay can be claimed.
        if state == "accepted":
            return ConsoleDispatchRecoveryState(
                kind=ConsoleDispatchRecoveryKind.REMOTE_ACCEPTED,
                assistant_message_id=assistant_id,
                conversation_id=conversation_id,
                visible_copy=(
                    f"{CONSOLE_UNCONFIRMED_ACCEPTED_COPY} Send a new message to continue."
                ),
                actions=(),
            )
        if state == "dispatch_started":
            return ConsoleDispatchRecoveryState(
                kind=ConsoleDispatchRecoveryKind.REMOTE_DISPATCH_STARTED,
                assistant_message_id=assistant_id,
                conversation_id=conversation_id,
                visible_copy=(
                    f"{CONSOLE_UNCONFIRMED_STARTED_COPY} Send a new message to continue."
                ),
                actions=(),
            )
        return None

    @staticmethod
    def _valid_reconcile_pair(row: sqlite3.Row) -> bool:
        return bool(
            row["conversation_deleted"] == 0
            and row["user_role"] == "user"
            and row["assistant_role"] == "assistant"
            and row["user_conversation_id"] == row["conversation_id"]
            and row["assistant_conversation_id"] == row["conversation_id"]
            and row["user_deleted"] == 0
            and row["assistant_deleted"] == 0
            and row["current_user_version"] == row["user_message_version"]
            and ConsoleDispatchRepository._positive_versions(
                row["checkpoint_revision"],
                row["user_message_version"],
                row["assistant_message_version"],
                row["current_assistant_version"],
            )
        )

    @staticmethod
    def _active_path_ids(
        cursor: sqlite3.Cursor, conversation_id: str
    ) -> frozenset[str]:
        rows = cursor.execute(
            _ACTIVE_OWNER_SELECT + " SELECT message_id FROM active_path",
            (conversation_id, conversation_id),
        ).fetchall()
        return frozenset(str(row[0]) for row in rows)

    @staticmethod
    def _delete_exact_checkpoint(cursor: sqlite3.Cursor, row: sqlite3.Row) -> None:
        deleted = cursor.execute(
            """
            DELETE FROM console_dispatch_checkpoints
             WHERE assistant_message_id = ? AND state = ?
               AND checkpoint_revision = ? AND user_message_version = ?
               AND assistant_message_version = ?
            """,
            (
                row["assistant_message_id"],
                row["state"],
                row["checkpoint_revision"],
                row["user_message_version"],
                row["assistant_message_version"],
            ),
        )
        if deleted.rowcount != 1:
            raise sqlite3.IntegrityError("Checkpoint reconciliation delete failed.")
        CharactersRAGDB._advance_semantic_graph_epoch(cursor)

    @staticmethod
    def _quarantined(
        conversation_id: str,
        assistant_message_id: str,
        error_code: str,
    ) -> ConsoleDispatchRecoveryState:
        bounded = (
            error_code
            if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", error_code or "")
            else "invalid_checkpoint"
        )
        logger.warning("console_dispatch_recovery_quarantined error_code={}", bounded)
        return ConsoleDispatchRecoveryState(
            kind=ConsoleDispatchRecoveryKind.QUARANTINED,
            assistant_message_id=assistant_message_id,
            conversation_id=conversation_id,
            visible_copy=(
                "Imported response remains paused as read-only history. Local response recovery is unavailable."
                if bounded == "imported_history"
                else "Dispatch recovery is unavailable because persisted ownership is invalid."
            ),
            actions=(),
            error_code=bounded,
        )

    def cas_state(
        self, transition: ConsoleDispatchTransition
    ) -> ConsoleDispatchWriteResult:
        """Coordinate one dispatch-state compare-and-swap."""

        with self.db.transaction(immediate=True) as cursor:
            exists = cursor.execute(
                "SELECT 1 FROM messages WHERE id = ?",
                (transition.assistant_message_id,),
            ).fetchone()
            if exists is None:
                return self._cas_state_uncoordinated(transition)
            return self.db.coordinate_semantic_mutation(
                cursor,
                message_id=transition.assistant_message_id,
                creation_reason="dispatch_state",
                mutate=lambda _cursor: self._cas_state_uncoordinated(transition),
            )

    def _cas_state_uncoordinated(
        self, transition: ConsoleDispatchTransition
    ) -> ConsoleDispatchWriteResult:
        """Apply an expected-revision accepted/dispatch-started transition.

        ``accepted -> accepted`` is only a Retry response's press rotating the
        attempt of its own checkpoint (ADR-079 amendment 2026-11-30).
        """
        from tldw_chatbook.DB.mobile_consolidation_receipts import _imported_chat_records

        rotation = transition.new_state is ConsoleDispatchCheckpointState.ACCEPTED
        if (
            not isinstance(transition.expected_state, ConsoleDispatchCheckpointState)
            or not isinstance(transition.new_state, ConsoleDispatchCheckpointState)
            or (
                transition.new_state
                is not ConsoleDispatchCheckpointState.DISPATCH_STARTED
                and not (rotation and transition.expected_state is transition.new_state)
            )
            or transition.expected_state
            not in {
                ConsoleDispatchCheckpointState.ACCEPTED,
                ConsoleDispatchCheckpointState.DISPATCH_STARTED,
            }
            or not self._positive_versions(
                transition.expected_checkpoint_revision,
                transition.expected_user_message_version,
                transition.expected_assistant_message_version,
            )
            or type(transition.new_attempt_id) is not str
            or not self._valid_identifier(transition.new_attempt_id)
        ):
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid dispatch transition."
            )
        with self.db.transaction(immediate=True) as cursor:
            budget = _TraceReadBudget()
            if (
                transition.assistant_message_id
                in _imported_chat_records(cursor.connection, budget)["message"]
            ):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            _admit_owner_read(
                cursor, budget, assistant_id=transition.assistant_message_id
            )
            row = self._owner_by_assistant(cursor, transition.assistant_message_id)
            if row is None:
                return self._write_status(ConsoleDispatchResultStatus.NOT_FOUND)
            if not self._matches_transition(row, transition):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            authority_json = row["frozen_authority_json"]
            if rotation:
                if row["attempt_id"] == transition.new_attempt_id:
                    raise ConsoleDispatchCheckpointValidationError(
                        "Invalid dispatch transition."
                    )
                # Account for decoding and canonical verification before the codec.
                budget.json(authority_json)
                budget.json(authority_json)
                authority = parse_console_turn_library_authority_json(authority_json)
                if authority.attempt_id != row["attempt_id"]:
                    raise ConsoleDispatchCheckpointValidationError(
                        "Invalid dispatch transition."
                    )
                # Replacement uses the same shape and a different attempt identifier.
                budget.json(authority_json)
                budget.value(transition.new_attempt_id, text_copies=3)
                authority_json = dump_console_turn_library_authority_json(
                    dataclasses.replace(authority, attempt_id=transition.new_attempt_id)
                )
            next_message_version = transition.expected_assistant_message_version + 1
            now = self.db._get_current_utc_timestamp_iso()
            updated_message = cursor.execute(
                """
                UPDATE messages
                   SET assistant_generation_state = ?, version = ?,
                       last_modified = ?, client_id = ?
                 WHERE id = ? AND conversation_id = ? AND role = 'assistant'
                   AND assistant_generation_state = ? AND version = ? AND deleted = 0
                """,
                (
                    transition.new_state.value,
                    next_message_version,
                    now,
                    self.db.client_id,
                    transition.assistant_message_id,
                    row["conversation_id"],
                    transition.expected_state.value,
                    transition.expected_assistant_message_version,
                ),
            )
            if updated_message.rowcount != 1:
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            updated_checkpoint = cursor.execute(
                """
                UPDATE console_dispatch_checkpoints
                   SET state = ?, attempt_id = ?, frozen_authority_json = ?,
                       checkpoint_revision = checkpoint_revision + 1,
                       assistant_message_version = ?,
                       updated_at = CURRENT_TIMESTAMP
                 WHERE assistant_message_id = ? AND state = ?
                   AND checkpoint_revision = ? AND user_message_version = ?
                   AND assistant_message_version = ?
                """,
                (
                    transition.new_state.value,
                    transition.new_attempt_id,
                    authority_json,
                    next_message_version,
                    transition.assistant_message_id,
                    transition.expected_state.value,
                    transition.expected_checkpoint_revision,
                    transition.expected_user_message_version,
                    transition.expected_assistant_message_version,
                ),
            )
            if updated_checkpoint.rowcount != 1:
                raise sqlite3.IntegrityError(
                    "Checkpoint state CAS lost after owner CAS."
                )
            self.db._advance_semantic_graph_epoch(cursor)
            updated_row = self._owner_by_assistant(
                cursor, transition.assistant_message_id
            )
            if updated_row is None:
                raise sqlite3.DatabaseError("Committed checkpoint is unavailable.")
            checkpoint, error_code = self._checkpoint_from_row(updated_row)
            if checkpoint is None:
                raise ConsoleDispatchCheckpointValidationError(
                    error_code or "Committed checkpoint is invalid."
                )
            payload_hash = self._message_payload_hash(
                content=updated_row["assistant_content"],
                state=transition.new_state.value,
                thinking_blocks_json=updated_row["thinking_blocks_json"],
            )
            return ConsoleDispatchWriteResult(
                ConsoleDispatchResultStatus.COMMITTED,
                checkpoint,
                next_message_version,
                payload_hash,
            )

    def settle_with_assistant(
        self, settlement: ConsoleAssistantSettlement
    ) -> ConsoleDispatchWriteResult:
        """Coordinate terminal assistant settlement."""

        with self.db.transaction(immediate=True) as cursor:
            exists = cursor.execute(
                "SELECT 1 FROM messages WHERE id = ?",
                (settlement.assistant_message_id,),
            ).fetchone()
            if exists is None:
                return self._settle_with_assistant_uncoordinated(settlement)
            result = self.db.coordinate_semantic_mutation(
                cursor,
                message_id=settlement.assistant_message_id,
                creation_reason="dispatch_settlement",
                mutate=lambda _cursor: self._settle_with_assistant_uncoordinated(
                    settlement
                ),
            )
            if (
                result.status is ConsoleDispatchResultStatus.COMMITTED
                and settlement.terminal_state == "complete"
            ):
                self._seal_replacement_attempt(cursor, settlement)
            return result

    @staticmethod
    def _seal_replacement_attempt(
        cursor: sqlite3.Cursor, settlement: ConsoleAssistantSettlement
    ) -> None:
        """Seal a Regenerate's replacement mix-in attempt on its final revision.

        TASK-33621.195: a Regenerate reply now settles through its checkpoint
        here instead of the ordinary terminal write, which seals the attempt
        it replaces (``seal_attempt_result``). That needs the revision this
        settlement just created, so it runs after the coordinated mutation.
        A normal send's attempt replaces nothing and is left alone.
        """
        row = cursor.execute(
            "SELECT conversation_id FROM console_prompt_mixin_attempts "
            "WHERE assistant_message_id = ? AND replaces_attempt_id IS NOT NULL",
            (settlement.assistant_message_id,),
        ).fetchone()
        if row is None:
            return
        from tldw_chatbook.DB.console_prompt_mixins import seal_attempt_result

        seal_attempt_result(
            cursor,
            conversation_id=str(row[0]),
            assistant_message_id=settlement.assistant_message_id,
            metadata_json=settlement.metadata_json,
        )

    def _settle_with_assistant_uncoordinated(
        self, settlement: ConsoleAssistantSettlement
    ) -> ConsoleDispatchWriteResult:
        """Commit terminal assistant state and delete its checkpoint atomically."""
        from tldw_chatbook.DB.mobile_consolidation_receipts import _imported_chat_records

        if (
            settlement.terminal_state
            not in {"complete", "stopped", "failed", "discarded"}
            or type(settlement.content) is not str
            or not isinstance(
                settlement.expected_checkpoint_state,
                ConsoleDispatchCheckpointState,
            )
            or not self._positive_versions(
                settlement.expected_checkpoint_revision,
                settlement.expected_user_message_version,
                settlement.expected_assistant_message_version,
            )
        ):
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid assistant settlement."
            )
        if settlement.metadata_json is not None:
            try:
                metadata = json.loads(settlement.metadata_json)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid assistant metadata."
                ) from exc
            if type(metadata) is not dict:
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid assistant metadata."
                )
        terminal_mark_type = None
        ordinary = MessageMetadata.from_json(settlement.metadata_json)
        video = VideoGenerationMetadata.from_json(settlement.metadata_json)
        metadata_receipt = (
            video.terminal_receipt_id
            if video is not None
            else ordinary.terminal_receipt_id
            if ordinary is not None
            else ""
        )
        attention_terminal = settlement.terminal_state in {"complete", "failed"}
        if (
            attention_terminal != (settlement.terminal_receipt_id is not None)
            or bool(metadata_receipt)
            != (settlement.terminal_receipt_id is not None)
            or (
                settlement.terminal_receipt_id is not None
                and metadata_receipt != settlement.terminal_receipt_id
            )
        ):
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid terminal receipt settlement."
            )
        if settlement.terminal_receipt_id is not None:
            try:
                terminal_mark_type = self.local_marks.console_unseen_mark_type(
                    settlement.terminal_receipt_id
                )
            except ValueError as exc:
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid terminal receipt settlement."
                ) from exc
        if settlement.usage_json is not None:
            try:
                usage = json.loads(settlement.usage_json)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid assistant usage."
                ) from exc
            if type(usage) is not dict:
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid assistant usage."
                )
        terminal_continuation = None
        canonical_continuation = None
        canonical_thinking = None
        if settlement.thinking_blocks_json is not None:
            try:
                canonical_thinking = dump_thinking_blocks_json(
                    parse_thinking_blocks_json(settlement.thinking_blocks_json)
                )
            except ThinkingEnvelopeValidationError as exc:
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid terminal thinking."
                ) from exc
        if settlement.provider_continuation_json is not None:
            try:
                terminal_continuation = parse_provider_continuation_json(
                    settlement.provider_continuation_json
                )
                canonical_continuation = dump_provider_continuation_json(
                    terminal_continuation
                )
            except ContinuationValidationError as exc:
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid terminal continuation."
                ) from exc
            if (
                settlement.terminal_state != "complete"
                or terminal_continuation.state != "complete"
                or terminal_continuation.rounds[-1].assistant_content
                != settlement.content
            ):
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid terminal continuation."
                )
        with self.db.transaction(immediate=True) as cursor:
            budget = _TraceReadBudget()
            imported = _imported_chat_records(cursor.connection, budget)
            stamp = imported["message"].get(settlement.assistant_message_id)
            if stamp is not None and (
                settlement.terminal_state != "discarded"
                or imported["checkpoint"].get(settlement.assistant_message_id) != stamp
            ):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            _admit_owner_read(
                cursor, budget, assistant_id=settlement.assistant_message_id
            )
            row = self._owner_by_assistant(cursor, settlement.assistant_message_id)
            if row is not None:
                _admit_owner_json(row, budget)
                if stamp is not None and (
                    imported["message"].get(row["user_message_id"]) != stamp
                    or self._checkpoint_from_row(row)[0] is None
                ):
                    return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            if row is None:
                return self._write_status(ConsoleDispatchResultStatus.NOT_FOUND)
            if not self._matches_settlement(row, settlement):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            if (
                terminal_continuation is not None
                and not self._continuation_matches_destination(
                    row, terminal_continuation
                )
            ):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            next_message_version = settlement.expected_assistant_message_version + 1
            now = self.db._get_current_utc_timestamp_iso()
            updated = cursor.execute(
                """
                UPDATE messages
                   SET content = ?, metadata_json = ?, usage_json = ?,
                       provider_continuation_json = ?, thinking_blocks_json = ?,
                       assistant_generation_state = ?, version = ?,
                       last_modified = ?, client_id = ?
                 WHERE id = ? AND conversation_id = ? AND role = 'assistant'
                   AND assistant_generation_state = ? AND version = ? AND deleted = 0
                """,
                (
                    settlement.content,
                    settlement.metadata_json,
                    settlement.usage_json,
                    canonical_continuation,
                    canonical_thinking,
                    settlement.terminal_state,
                    next_message_version,
                    now,
                    self.db.client_id,
                    settlement.assistant_message_id,
                    row["conversation_id"],
                    settlement.expected_checkpoint_state.value,
                    settlement.expected_assistant_message_version,
                ),
            )
            if updated.rowcount != 1:
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            message_ids: Mapping[str, str] = {
                settlement.assistant_message_id: settlement.assistant_message_id,
                "assistant": settlement.assistant_message_id,
            }
            with _scoped_console_transaction_writer(
                cursor, str(row["conversation_id"])
            ) as writer:
                for contribution in settlement.contributions:
                    if isinstance(
                        contribution, ConsoleExactNativeIdTransactionContribution
                    ):
                        contribution.write_exact(
                            writer=writer,
                            conversation_id=str(row["conversation_id"]),
                            native_message_ids=message_ids,
                        )
                    else:
                        contribution.write(
                            writer=writer,
                            conversation_id=str(row["conversation_id"]),
                            message_ids=message_ids,
                        )
            if terminal_mark_type is not None:
                self.local_marks.set_console_terminal_with_cursor(
                    cursor,
                    str(row["conversation_id"]),
                    settlement.terminal_receipt_id,
                    settlement.terminal_state,
                    created_at=now,
                    updated_at=now,
                )
            deleted = cursor.execute(
                """
                DELETE FROM console_dispatch_checkpoints
                 WHERE assistant_message_id = ? AND state = ?
                   AND checkpoint_revision = ? AND user_message_version = ?
                   AND assistant_message_version = ?
                """,
                (
                    settlement.assistant_message_id,
                    settlement.expected_checkpoint_state.value,
                    settlement.expected_checkpoint_revision,
                    settlement.expected_user_message_version,
                    settlement.expected_assistant_message_version,
                ),
            )
            if deleted.rowcount != 1:
                raise sqlite3.IntegrityError(
                    "Checkpoint settlement delete lost after owner CAS."
                )
            self.db._advance_semantic_graph_epoch(cursor)
            return ConsoleDispatchWriteResult(
                ConsoleDispatchResultStatus.COMMITTED,
                None,
                next_message_version,
                self._message_payload_hash(
                    content=settlement.content,
                    state=settlement.terminal_state,
                    provider_continuation_json=canonical_continuation,
                    thinking_blocks_json=canonical_thinking,
                ),
            )

    def handoff_to_provider_continuation(
        self, handoff: ConsoleContinuationHandoff
    ) -> ConsoleDispatchWriteResult:
        """Coordinate dispatch-to-continuation ownership handoff."""

        with self.db.transaction(immediate=True) as cursor:
            exists = cursor.execute(
                "SELECT 1 FROM messages WHERE id = ?",
                (handoff.assistant_message_id,),
            ).fetchone()
            if exists is None:
                return self._handoff_to_provider_continuation_uncoordinated(handoff)
            return self.db.coordinate_semantic_mutation(
                cursor,
                message_id=handoff.assistant_message_id,
                creation_reason="continuation_handoff",
                mutate=lambda _cursor: (
                    self._handoff_to_provider_continuation_uncoordinated(handoff)
                ),
            )

    def _handoff_to_provider_continuation_uncoordinated(
        self, handoff: ConsoleContinuationHandoff
    ) -> ConsoleDispatchWriteResult:
        """Commit ADR-063 ownership and remove dispatch ownership atomically."""
        from tldw_chatbook.DB.mobile_consolidation_receipts import _imported_chat_records

        if not self._positive_versions(
            handoff.expected_checkpoint_revision,
            handoff.expected_user_message_version,
            handoff.expected_assistant_message_version,
        ):
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid continuation handoff."
            )
        try:
            continuation = parse_provider_continuation_json(
                handoff.provider_continuation_json
            )
            canonical = dump_provider_continuation_json(continuation)
        except ContinuationValidationError as exc:
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid continuation handoff."
            ) from exc
        if continuation.state != "active" or canonical is None:
            raise ConsoleDispatchCheckpointValidationError(
                "Continuation handoff must be active."
            )
        with self.db.transaction(immediate=True) as cursor:
            budget = _TraceReadBudget()
            if (
                handoff.assistant_message_id
                in _imported_chat_records(cursor.connection, budget)["message"]
            ):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            _admit_owner_read(cursor, budget, assistant_id=handoff.assistant_message_id)
            row = self._owner_by_assistant(cursor, handoff.assistant_message_id)
            if row is None:
                return self._write_status(ConsoleDispatchResultStatus.NOT_FOUND)
            if not self._matches_handoff(row, handoff):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            if not self._continuation_matches_destination(row, continuation):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            expected_state = row["state"]
            next_message_version = handoff.expected_assistant_message_version + 1
            now = self.db._get_current_utc_timestamp_iso()
            updated = cursor.execute(
                """
                UPDATE messages
                   SET provider_continuation_json = ?,
                       assistant_generation_state = 'continuation_active',
                       version = ?, last_modified = ?, client_id = ?
                 WHERE id = ? AND conversation_id = ? AND role = 'assistant'
                   AND assistant_generation_state = ? AND version = ? AND deleted = 0
                """,
                (
                    canonical,
                    next_message_version,
                    now,
                    self.db.client_id,
                    handoff.assistant_message_id,
                    row["conversation_id"],
                    expected_state,
                    handoff.expected_assistant_message_version,
                ),
            )
            if updated.rowcount != 1:
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            deleted = cursor.execute(
                """
                DELETE FROM console_dispatch_checkpoints
                 WHERE assistant_message_id = ? AND state = ?
                   AND checkpoint_revision = ? AND user_message_version = ?
                   AND assistant_message_version = ?
                """,
                (
                    handoff.assistant_message_id,
                    expected_state,
                    handoff.expected_checkpoint_revision,
                    handoff.expected_user_message_version,
                    handoff.expected_assistant_message_version,
                ),
            )
            if deleted.rowcount != 1:
                raise sqlite3.IntegrityError(
                    "Checkpoint handoff delete lost after owner CAS."
                )
            self.db._advance_semantic_graph_epoch(cursor)
            content = row["assistant_content"]
            return ConsoleDispatchWriteResult(
                ConsoleDispatchResultStatus.COMMITTED,
                None,
                next_message_version,
                self._message_payload_hash(
                    content=content,
                    state="continuation_active",
                    provider_continuation_json=canonical,
                    thinking_blocks_json=row["thinking_blocks_json"],
                ),
            )

    def normalize_provider_continuation_owner(
        self,
        *,
        conversation_id: str,
        assistant_message_id: str,
        expected_message_version: int,
        expected_state: str | None,
        provider_continuation_json: str,
    ) -> ConsoleDispatchWriteResult:
        """Coordinate legacy continuation-owner normalization."""

        with self.db.transaction(immediate=True) as cursor:
            exists = cursor.execute(
                "SELECT 1 FROM messages WHERE id = ?",
                (assistant_message_id,),
            ).fetchone()
            if exists is None:
                return self._normalize_provider_continuation_owner_uncoordinated(
                    conversation_id=conversation_id,
                    assistant_message_id=assistant_message_id,
                    expected_message_version=expected_message_version,
                    expected_state=expected_state,
                    provider_continuation_json=provider_continuation_json,
                )
            return self.db.coordinate_semantic_mutation(
                cursor,
                message_id=assistant_message_id,
                creation_reason="continuation_normalize",
                mutate=lambda _cursor: (
                    self._normalize_provider_continuation_owner_uncoordinated(
                        conversation_id=conversation_id,
                        assistant_message_id=assistant_message_id,
                        expected_message_version=expected_message_version,
                        expected_state=expected_state,
                        provider_continuation_json=provider_continuation_json,
                    )
                ),
            )

    def _normalize_provider_continuation_owner_uncoordinated(
        self,
        *,
        conversation_id: str,
        assistant_message_id: str,
        expected_message_version: int,
        expected_state: str | None,
        provider_continuation_json: str,
    ) -> ConsoleDispatchWriteResult:
        """CAS one checkpoint-free legacy owner to continuation_active."""
        from tldw_chatbook.DB.mobile_consolidation_receipts import _imported_chat_records

        if (
            not self._valid_identifier(conversation_id)
            or not self._valid_identifier(assistant_message_id)
            or not self._positive_versions(expected_message_version)
        ):
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid continuation normalization."
            )
        try:
            continuation = parse_provider_continuation_json(provider_continuation_json)
            canonical = dump_provider_continuation_json(continuation)
        except ContinuationValidationError as exc:
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid continuation normalization."
            ) from exc
        if continuation.state != "active" or canonical is None:
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid continuation normalization."
            )
        with self.db.transaction(immediate=True) as cursor:
            if (
                assistant_message_id
                in _imported_chat_records(cursor.connection, _TraceReadBudget())[
                    "message"
                ]
            ):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            active_ids = self._active_path_ids(cursor, conversation_id)
            if assistant_message_id not in active_ids:
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            row = cursor.execute(
                """
                SELECT id, conversation_id, role, deleted, version,
                       assistant_generation_state, provider_continuation_json,
                       content
                  FROM messages
                 WHERE id = ?
                """,
                (assistant_message_id,),
            ).fetchone()
            if (
                row is None
                or row["conversation_id"] != conversation_id
                or row["role"] != "assistant"
                or row["deleted"] != 0
                or row["version"] != expected_message_version
                or row["assistant_generation_state"] != expected_state
                or row["provider_continuation_json"] != canonical
            ):
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            next_version = expected_message_version + 1
            now = self.db._get_current_utc_timestamp_iso()
            updated = cursor.execute(
                """
                UPDATE messages
                   SET assistant_generation_state = 'continuation_active',
                       version = ?, last_modified = ?, client_id = ?
                 WHERE id = ? AND conversation_id = ? AND role = 'assistant'
                   AND deleted = 0 AND version = ?
                   AND assistant_generation_state IS ?
                   AND provider_continuation_json = ?
                """,
                (
                    next_version,
                    now,
                    self.db.client_id,
                    assistant_message_id,
                    conversation_id,
                    expected_message_version,
                    expected_state,
                    canonical,
                ),
            )
            if updated.rowcount != 1:
                return self._write_status(ConsoleDispatchResultStatus.CONFLICT)
            return ConsoleDispatchWriteResult(
                ConsoleDispatchResultStatus.COMMITTED,
                None,
                next_version,
                self._message_payload_hash(
                    content=str(row["content"] or ""),
                    state="continuation_active",
                    provider_continuation_json=canonical,
                ),
            )

    def provider_continuation_owner_snapshot(
        self, *, conversation_id: str, assistant_message_id: str
    ) -> Mapping[str, object] | None:
        """Freshly read one valid active-path ADR-063 owner for CAS recovery."""
        from tldw_chatbook.DB.mobile_consolidation_receipts import _imported_chat_records

        try:
            with self.db.transaction() as cursor:
                if (
                    assistant_message_id
                    in _imported_chat_records(cursor.connection, _TraceReadBudget())[
                        "message"
                    ]
                ):
                    return None
                if assistant_message_id not in self._active_path_ids(
                    cursor, conversation_id
                ):
                    return None
                row = cursor.execute(
                    """
                    SELECT id, conversation_id, role, deleted, version,
                           assistant_generation_state, provider_continuation_json,
                           content
                      FROM messages
                     WHERE id = ?
                    """,
                    (assistant_message_id,),
                ).fetchone()
                if (
                    row is None
                    or row["conversation_id"] != conversation_id
                    or row["role"] != "assistant"
                    or row["deleted"] != 0
                    or type(row["version"]) is not int
                ):
                    return None
                safe = read_provider_continuation_json(
                    row["provider_continuation_json"]
                )
                if safe.checkpoint is None or safe.checkpoint.state != "active":
                    return None
                canonical = dump_provider_continuation_json(safe.checkpoint)
                if canonical is None:
                    return None
                return {
                    "checkpoint": safe.checkpoint,
                    "canonical": canonical,
                    "state": row["assistant_generation_state"],
                    "version": int(row["version"]),
                    "content": str(row["content"] or ""),
                }
        except (sqlite3.Error, ValueError, RuntimeError):
            return None

    @staticmethod
    def _continuation_matches_destination(
        row: sqlite3.Row, continuation: object
    ) -> bool:
        try:
            destination = parse_console_resolved_destination_json(
                row["resolved_destination_json"]
            )
            if continuation.schema_version not in {3, 4}:
                return False
            validate_continuation_restore(
                continuation,
                ContinuationRestoreTarget(
                    provider=destination.continuation_provider,
                    protocol=destination.continuation_protocol,
                    model=destination.model,
                    api_base_url=destination.continuation_base_url,
                    selected_provider=destination.provider,
                    native_target=continuation.native_target,
                ),
            )
            return True
        except (
            AttributeError,
            ContinuationValidationError,
            ContinuationConflictError,
            ConsoleDispatchCheckpointValidationError,
        ):
            return False

    @staticmethod
    def _validate_acceptance(acceptance: ConsoleDurableTurnAcceptance) -> None:
        if (
            not isinstance(acceptance, ConsoleDurableTurnAcceptance)
            or acceptance.origin not in {"manual", "queued", "agent_chat_start"}
            or (acceptance.origin != "queued" and acceptance.queue_entry_id is not None)
            or (acceptance.origin == "queued" and not acceptance.queue_entry_id)
            or (
                acceptance.origin == "agent_chat_start"
                and (
                    acceptance.attachments
                    or type(acceptance.handoff_draft_revision) is not int
                    or acceptance.handoff_draft_revision < 1
                    or not isinstance(
                        acceptance.agent_chat_start, AgentChatStartMetadata
                    )
                    or acceptance.agent_chat_start_attempt_id
                    != acceptance.agent_chat_start.attempt_id
                    or not ConsoleDispatchRepository._valid_identifier(
                        acceptance.agent_chat_start_attempt_id
                    )
                )
            )
            or (
                acceptance.origin != "agent_chat_start"
                and (
                    acceptance.agent_chat_start_attempt_id is not None
                    or acceptance.agent_chat_start is not None
                )
            )
            or any(
                not ConsoleDispatchRepository._valid_identifier(value)
                for value in (
                    acceptance.conversation_id,
                    acceptance.user_message_id,
                    acceptance.assistant_message_id,
                    acceptance.preparation_id,
                    acceptance.attempt_id,
                )
            )
            or (
                acceptance.parent_message_id is not None
                and not ConsoleDispatchRepository._valid_identifier(
                    acceptance.parent_message_id
                )
            )
            or (
                acceptance.queue_entry_id is not None
                and not ConsoleDispatchRepository._valid_identifier(
                    acceptance.queue_entry_id
                )
            )
            or acceptance.user_message_id == acceptance.assistant_message_id
            or acceptance.attempt_id != acceptance.frozen_authority.attempt_id
            or type(acceptance.user_content) is not str
            or type(acceptance.attachments) is not tuple
            or type(acceptance.contributions) is not tuple
            or (
                acceptance.user_root_fork
                and (
                    acceptance.origin == "agent_chat_start"
                    or acceptance.continuation_receipt is not None
                )
            )
            or (
                acceptance.origin == "agent_chat_start"
                and acceptance.continuation_receipt is not None
            )
            or type(acceptance.user_root_fork) is not bool
            or (acceptance.user_root_fork and acceptance.parent_message_id is not None)
        ):
            raise ConsoleDispatchCheckpointValidationError(
                "Invalid durable turn acceptance."
            )

    @staticmethod
    def _validated_attachments(
        acceptance: ConsoleDurableTurnAcceptance,
    ) -> tuple[tuple[int, bytes, str, str], ...]:
        if (
            acceptance.attachments
            and not acceptance.reconstructability.attachments_reconstructable
        ):
            raise ConsoleDispatchCheckpointValidationError(
                "Accepted attachments must be reconstructable."
            )
        normalized: list[tuple[int, bytes, str, str]] = []
        positions: set[int] = set()
        for attachment in acceptance.attachments:
            if not isinstance(attachment, Mapping):
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid accepted attachment."
                )
            position = attachment.get("position")
            data = attachment.get("data")
            mime_type = attachment.get("mime_type")
            display_name = attachment.get("display_name", "")
            if (
                type(position) is not int
                or position < 0
                or position in positions
                or type(data) is not bytes
                or type(mime_type) is not str
                or not mime_type.strip()
                or type(display_name) is not str
            ):
                raise ConsoleDispatchCheckpointValidationError(
                    "Invalid accepted attachment."
                )
            positions.add(position)
            normalized.append((position, data, mime_type, display_name))
        return tuple(sorted(normalized))

    @staticmethod
    def _valid_identifier(value: object) -> bool:
        return type(value) is str and _IDENTIFIER_RE.fullmatch(value) is not None

    @staticmethod
    def _positive_versions(*values: int) -> bool:
        return all(type(value) is int and value > 0 for value in values)

    @staticmethod
    def _owner_by_assistant(
        cursor: sqlite3.Cursor, assistant_message_id: str
    ) -> sqlite3.Row | None:
        return cursor.execute(
            _OWNER_SELECT + " WHERE checkpoint.assistant_message_id = ?",
            (assistant_message_id,),
        ).fetchone()

    @staticmethod
    def _checkpoint_from_row(
        row: sqlite3.Row,
    ) -> tuple[ConsoleDispatchCheckpoint | None, str | None]:
        try:
            thinking = read_thinking_blocks_json(row["thinking_blocks_json"])
            if (
                row["schema_version"] != 1
                or row["conversation_deleted"] != 0
                or row["user_role"] != "user"
                or row["assistant_role"] != "assistant"
                or row["user_conversation_id"] != row["conversation_id"]
                or row["assistant_conversation_id"] != row["conversation_id"]
                or row["user_deleted"] != 0
                or row["assistant_deleted"] != 0
                or row["current_user_version"] != row["user_message_version"]
                or row["current_assistant_version"] != row["assistant_message_version"]
                or row["assistant_state"] != row["state"]
                or row["provider_continuation_json"] is not None
                or thinking.warning is not None
                or not thinking.generation_actions_enabled
                or not ConsoleDispatchRepository._positive_versions(
                    row["checkpoint_revision"],
                    row["user_message_version"],
                    row["assistant_message_version"],
                )
                or row["origin"] not in {"manual", "queued", "agent_chat_start"}
                or (row["origin"] != "queued" and row["queue_entry_id"] is not None)
                or (row["origin"] == "queued" and not row["queue_entry_id"])
            ):
                return None, "invalid_checkpoint_owner"
            provenance = MessageMetadata.from_json(row["user_metadata_json"])
            if row["origin"] == "agent_chat_start":
                if (
                    provenance is None
                    or provenance.origin != "agent_chat_start"
                    or provenance.agent_chat_start is None
                    or provenance.agent_chat_start.attempt_id
                    != row["agent_chat_start_attempt_id"]
                ):
                    return None, "invalid_machine_provenance"
            elif row["agent_chat_start_attempt_id"] is not None:
                return None, "invalid_checkpoint_identity"
            identity_values = (
                row["assistant_message_id"],
                row["user_message_id"],
                row["conversation_id"],
                row["preparation_id"],
                row["attempt_id"],
            )
            if any(
                not ConsoleDispatchRepository._valid_identifier(value)
                for value in identity_values
            ) or (
                row["queue_entry_id"] is not None
                and not ConsoleDispatchRepository._valid_identifier(
                    row["queue_entry_id"]
                )
            ):
                return None, "invalid_checkpoint_identity"
            frozen_authority = parse_console_turn_library_authority_json(
                row["frozen_authority_json"]
            )
            if (
                row["state"] == ConsoleDispatchCheckpointState.ACCEPTED.value
                and row["attempt_id"] != frozen_authority.attempt_id
            ):
                return None, "invalid_checkpoint_identity"
            checkpoint = ConsoleDispatchCheckpoint(
                assistant_message_id=row["assistant_message_id"],
                user_message_id=row["user_message_id"],
                conversation_id=row["conversation_id"],
                preparation_id=row["preparation_id"],
                attempt_id=row["attempt_id"],
                state=ConsoleDispatchCheckpointState(row["state"]),
                checkpoint_revision=row["checkpoint_revision"],
                user_message_version=row["user_message_version"],
                assistant_message_version=row["assistant_message_version"],
                origin=row["origin"],
                agent_chat_start_attempt_id=row["agent_chat_start_attempt_id"],
                queue_entry_id=row["queue_entry_id"],
                frozen_authority=frozen_authority,
                mixin_snapshot_schema_version=row["mixin_snapshot_schema_version"],
                resolved_destination=parse_console_resolved_destination_json(
                    row["resolved_destination_json"]
                ),
                reconstructability=parse_console_dispatch_reconstructability_json(
                    row["reconstructability_json"]
                ),
            )
            return checkpoint, None
        except (ValueError, TypeError, ConsoleDispatchCheckpointValidationError):
            return None, "invalid_checkpoint_payload"

    @staticmethod
    def _matches_common(
        row: sqlite3.Row,
        *,
        checkpoint_revision: int,
        user_version: int,
        assistant_version: int,
    ) -> bool:
        return (
            row["conversation_deleted"] == 0
            and row["checkpoint_revision"] == checkpoint_revision
            and row["user_message_version"] == user_version
            and row["assistant_message_version"] == assistant_version
            and row["current_user_version"] == user_version
            and row["current_assistant_version"] == assistant_version
            and row["user_deleted"] == 0
            and row["assistant_deleted"] == 0
            and row["user_role"] == "user"
            and row["assistant_role"] == "assistant"
            and row["user_conversation_id"] == row["conversation_id"]
            and row["assistant_conversation_id"] == row["conversation_id"]
            and row["provider_continuation_json"] is None
        )

    @classmethod
    def _matches_transition(
        cls, row: sqlite3.Row, transition: ConsoleDispatchTransition
    ) -> bool:
        return (
            cls._matches_common(
                row,
                checkpoint_revision=transition.expected_checkpoint_revision,
                user_version=transition.expected_user_message_version,
                assistant_version=transition.expected_assistant_message_version,
            )
            and row["state"] == transition.expected_state.value
            and row["assistant_state"] == transition.expected_state.value
            and transition.expected_attempt_id in (None, row["attempt_id"])
        )

    @classmethod
    def _matches_settlement(
        cls, row: sqlite3.Row, settlement: ConsoleAssistantSettlement
    ) -> bool:
        return (
            cls._matches_common(
                row,
                checkpoint_revision=settlement.expected_checkpoint_revision,
                user_version=settlement.expected_user_message_version,
                assistant_version=settlement.expected_assistant_message_version,
            )
            and row["state"] == settlement.expected_checkpoint_state.value
            and row["assistant_state"] == settlement.expected_checkpoint_state.value
        )

    @classmethod
    def _matches_handoff(
        cls, row: sqlite3.Row, handoff: ConsoleContinuationHandoff
    ) -> bool:
        return (
            cls._matches_common(
                row,
                checkpoint_revision=handoff.expected_checkpoint_revision,
                user_version=handoff.expected_user_message_version,
                assistant_version=handoff.expected_assistant_message_version,
            )
            and row["state"] == ConsoleDispatchCheckpointState.DISPATCH_STARTED.value
            and row["assistant_state"] == row["state"]
        )

    @staticmethod
    def _write_status(
        status: ConsoleDispatchResultStatus,
    ) -> ConsoleDispatchWriteResult:
        return ConsoleDispatchWriteResult(status, None, None, None)

    @staticmethod
    def _message_payload_hash(
        *,
        content: str,
        state: str,
        provider_continuation_json: str | None = None,
        thinking_blocks_json: str | None = None,
    ) -> str:
        payload: dict[str, object] = {
            "assistant_generation_state": state,
            "content": content,
            "role": "assistant",
        }
        if provider_continuation_json is not None:
            payload["provider_continuation_json"] = provider_continuation_json
        if thinking_blocks_json is not None:
            payload["thinking_blocks_json"] = thinking_blocks_json
        return canonical_payload_hash(payload)


# -- Which window is writing a reply (TASK-33621.195, owner decision 2026-11-29) --
#
# Every reply with a device-local dispatch checkpoint -- a normal send, a Retry,
# a Discard, and since this task a Regenerate, Edit & resend or Continue -- is
# written by the window that holds its per-reply OS lock
# (``Utils.instance_lock.KeyedLivenessLocks``, the instance lock's liveness rule:
# a crash releases it). The lock files live in ``console_dispatch_locks/`` beside
# the ChaChaNotes database; the backup owner ``runtime.console_dispatch_locks``
# excludes them. These are the store's and controller's side of the rule, kept
# here because this module is already loaded wherever they run (the UI-ready
# census and the first-send warm-up list admit no new module):
#
# * a reply's lock is taken before its checkpoint row commits (the turn commit,
#   or the mix-in save of a pre-provider reply row), so no window ever reads an
#   unlocked checkpoint that this window is still preparing to send; until the
#   owner is published the lock is pinned against the release below;
# * a restored owner whose lock another window holds is presented as still being
#   written there: Retry and Discard disabled, the card and the composer saying
#   why, and a new send refused (AC#2, AC#8, AC#9);
# * a Retry or Discard claim takes the lock first, so two windows never both act
#   on one reply; the checkpoint compare-and-swap stays the single-dispatch guard
#   behind it (AC#1);
# * a lock lives as long as a live owner holds it, and is released when the reply
#   settles, is handed to recovery, its claim is released, or its stream ends;
# * the Console screen re-probes a still-being-written owner, and once the writer
#   lets go re-reads it from SQLite: the card clears (or offers Retry after a
#   crash) and the reply row shows what the writer saved.

#: The lock directory's name, beside the ChaChaNotes database file.
CONSOLE_DISPATCH_LOCK_DIRECTORY = "console_dispatch_locks"


def dispatch_lock_directory(db: object) -> Path | None:
    """The per-reply lock directory beside ``db``'s file; ``None`` in memory.

    An in-memory database is private to its process, so its windows (stores
    sharing one database object) use the locks' in-process registry instead.
    The backup owner ``runtime.console_dispatch_locks`` names the profile data
    directory's copy of this directory instead; its docstring says why.
    """
    path = getattr(db, "db_path", None)
    if getattr(db, "is_memory_db", False) or not isinstance(path, (str, PathLike)):
        return None
    if str(path) == ":memory:":
        return None
    return Path(path).parent / CONSOLE_DISPATCH_LOCK_DIRECTORY


#: The owners a window can dispatch or discard: a local, durable checkpoint.
_LOCKED_KINDS = frozenset(
    {ConsoleDispatchRecoveryKind.ACCEPTED, ConsoleDispatchRecoveryKind.DISPATCH_STARTED}
)
_TERMINAL_STATES = frozenset({"complete", "stopped", "failed", "discarded"})


def _store_guard(store: Any) -> Any:
    """The store's state lock (an RLock), or no lock for a lock-free fake."""
    guard = getattr(store, "_preparation_lock", None)
    return nullcontext() if guard is None else guard


def dispatch_locks_for(store: Any) -> KeyedLivenessLocks | None:
    """Return this window's dispatch locks for the store's database, if any."""
    database = getattr(getattr(store, "persistence", None), "db", None)
    if database is None:
        return None
    stale = None
    with _store_guard(store):  # one registry per store, even across threads
        locks = getattr(store, "_console_dispatch_locks", None)
        if locks is None or not locks.bound_to(database):
            stale = locks  # the store moved to another database
            locks = KeyedLivenessLocks(dispatch_lock_directory(database), database)
            store._console_dispatch_locks = locks
            store._console_dispatch_lock_pins = {}
    if stale is not None:
        stale.release_all()
    return locks


def dispatch_lockable(recovery: ConsoleDispatchRecoveryState | None) -> bool:
    """Whether ``recovery`` is a device-local durable owner a lock guards."""
    return (
        recovery is not None
        and recovery.checkpoint is not None
        and recovery.kind in _LOCKED_KINDS
    )


def present_dispatch_liveness(
    store: Any, recovery: ConsoleDispatchRecoveryState | None
) -> ConsoleDispatchRecoveryState | None:
    """Mark a restored owner that another window is still writing."""
    if not dispatch_lockable(recovery) or recovery.in_flight:
        return recovery
    locks = dispatch_locks_for(store)
    if locks is None or not locks.held_elsewhere(recovery.assistant_message_id):
        return recovery
    return console_dispatch_recovery_held_elsewhere(recovery)


def acquire_dispatch_lock(store: Any, assistant_message_id: str) -> bool:
    """Take a reply's lock for this window; ``False`` only if another holds it."""
    locks = dispatch_locks_for(store)
    return True if locks is None else locks.acquire(assistant_message_id)


def release_dispatch_lock(store: Any, assistant_message_id: str) -> None:
    """Release a reply's lock if this window holds it."""
    locks = getattr(store, "_console_dispatch_locks", None)
    if locks is not None:
        with _store_guard(store):
            getattr(store, "_console_dispatch_lock_pins", {}).pop(
                assistant_message_id, None
            )
        locks.release(assistant_message_id)


def reserve_dispatch_lock(
    store: Any,
    assistant_message_id: str,
    owned: Callable[[], bool] | None = None,
) -> bool | None:
    """Take a reply's lock before its checkpoint row commits; pin it till published.

    Args:
        store: The window's store.
        assistant_message_id: The reply the checkpoint will name.
        owned: Whether the acceptance that reserved it still owns the turn.
            While it does, the stream-end release keeps the reservation;
            once it does not (the acceptance ended without publishing an
            owner), that release lets the lock go. ``None``: the reserver
            ends the reservation itself on every exit.

    Returns:
        ``None`` when another window holds the reply's lock; otherwise whether
        this call took it (``False``: this window already held it, and a
        failure here must not release it).
    """
    locks = dispatch_locks_for(store)
    if locks is None:
        return True
    if locks.holds(assistant_message_id):
        return False  # its owner (or reservation) already governs its release
    with _store_guard(store):
        store._console_dispatch_lock_pins[assistant_message_id] = owned
    if locks.acquire(assistant_message_id):
        return True
    with _store_guard(store):
        store._console_dispatch_lock_pins.pop(assistant_message_id, None)
    return None


def end_dispatch_lock_reservation(store: Any, assistant_message_id: str) -> None:
    """Release a reservation whose owner was never published (nothing to write)."""
    with _store_guard(store):
        pins = getattr(store, "_console_dispatch_lock_pins", {})
        reserved = assistant_message_id in pins
        pins.pop(assistant_message_id, None)
    if reserved:
        release_dispatch_lock(store, assistant_message_id)


def adopt_dispatch_lock(
    store: Any, recovery: ConsoleDispatchRecoveryState | None
) -> None:
    """Hold a just-published local owner's lock (re-entrant) and unpin it."""
    if not dispatch_lockable(recovery):
        return
    acquire_dispatch_lock(store, recovery.assistant_message_id)
    with _store_guard(store):
        getattr(store, "_console_dispatch_lock_pins", {}).pop(
            recovery.assistant_message_id, None
        )


def release_unowned_dispatch_locks(store: Any) -> None:
    """Release every lock no live owner of this window still holds.

    A live owner is in flight (a claim, or a reply past its compare-and-swap),
    a live turn this window accepted and has not handed to recovery, or a
    reservation whose acceptance still owns its turn (its owner not yet
    published). A held lock whose reservation's acceptance ended without
    publishing an owner is released here, with its pin.

    Each held lock is decided and released under the store's lock, which is
    where a reservation pins, a claim acquires and a publication sets its
    owner, so no snapshot can go stale between the decision and the release.
    A pin whose lock is not held yet is mid-acquire and is left to its
    reserver, whose own exit ends it.
    """
    locks = getattr(store, "_console_dispatch_locks", None)
    if locks is None:
        return
    for assistant_message_id in locks.held_ids():
        with _store_guard(store):
            if _lock_still_owned(store, assistant_message_id):
                continue
            getattr(store, "_console_dispatch_lock_pins", {}).pop(
                assistant_message_id, None
            )
            locks.release(assistant_message_id)


def _lock_still_owned(store: Any, assistant_message_id: str) -> bool:
    """Whether a live owner or a live reservation of this window owns the lock.

    Called with the store's lock held.
    """
    if any(
        recovery.assistant_message_id == assistant_message_id
        and (
            recovery.in_flight
            or (recovery.runtime_active and not recovery.recovery_needed)
        )
        for recovery in store._dispatch_recoveries_by_session.values()
    ):
        return True
    pins = getattr(store, "_console_dispatch_lock_pins", {})
    return assistant_message_id in pins and dispatch_reservation_owned(
        pins[assistant_message_id]
    )


def release_all_dispatch_locks(store: Any) -> None:
    """Release every lock this window holds (window teardown)."""
    locks = getattr(store, "_console_dispatch_locks", None)
    if locks is not None:
        with _store_guard(store):
            getattr(store, "_console_dispatch_lock_pins", {}).clear()
        locks.release_all()


def dispatch_reservation_owned(owned: Callable[[], bool] | None) -> bool:
    """Ask a reservation's acceptance whether it still owns the turn.

    ``None`` (a reserver that ends the reservation itself) and an error both
    keep the lock, as a live owner would.
    """
    if owned is None:
        return True
    try:
        return bool(owned())
    except Exception:  # noqa: BLE001 -- doubt keeps the lock
        return True


def dispatch_held_elsewhere(store: Any, session_id: str | None) -> bool:
    """Whether the session's presented owner is being written in another window.

    Reads the owner as stored, where hydration and a refused claim mark it:
    the presentation would also store this window's Retry offer, which a
    question must not change.
    """
    read = getattr(store, "dispatch_recovery_for_session", None)
    recovery = read(session_id) if callable(read) else None
    return bool(
        getattr(recovery, "recovery_needed", False)
        and getattr(recovery, "held_elsewhere", False)
    )


def dispatch_claim_refusal(store: Any, session_id: str) -> str | None:
    """The copy for a refused claim when another window holds the reply."""
    if dispatch_held_elsewhere(store, session_id):
        return CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY
    return None


#: The store's refusal to change branches while any dispatch checkpoint lives.
PENDING_BRANCH_REFUSAL = (
    "Resolve pending dispatch before changing conversation branches."
)


def pending_dispatch_branch_refusal(
    controller: Any, session_id: str, error: ValueError
) -> Any:
    """Refuse a Regenerate or Edit & resend that the store's branch guard stopped.

    A window that opened the chat before another window started a reply has
    no card for it; its Regenerate or Edit & resend reaches the store's branch
    guard, which refuses while the other reply's checkpoint lives. This
    re-reads the owner (so the card appears) and refuses with its reason,
    instead of letting the guard's error end the window's worker.
    """
    if str(error) != PENDING_BRANCH_REFUSAL:
        raise error
    return controller._block(
        session_id, pending_dispatch_refusal_copy(controller, session_id)
    )


#: The store's refusal to move the cursor off a dispatch checkpoint's reply.
CURSOR_REFUSAL = "Conversation cursor change was refused."

#: The reply that caused a refusal settled before its owner was read again.
DISPATCH_REFUSAL_OVER_COPY = "The pending response has just ended. Try again."


def branch_move_refused(move: Callable[..., Any], *args: Any) -> bool:
    """Run one branch change; True when a dispatch checkpoint's guard refused it.

    The branch guard and the cursor guard refuse while a checkpoint lives in
    the chat (another window's reply, or this one's), in the same transaction
    as the change. Any other error is raised.
    """
    try:
        move(*args)
    except (ValueError, RuntimeError) as error:
        if str(error) not in {PENDING_BRANCH_REFUSAL, CURSOR_REFUSAL}:
            raise
        return True
    return False


def pending_dispatch_refusal_copy(
    controller: Any, session_id: str, before: str = "sending another message"
) -> str:
    """Re-read the chat's owner, so its card appears, and return the refusal.

    For a branch guard's refusal, and for a pending reply's save that found
    another owner: a Continue, or a Regenerate or Edit & resend that passed the
    guard before the other window's reply started. ``before`` names the action
    the user must wait with.

    This window's own live owner is not re-read: the stored one is never live,
    and putting it in its place ends the turn that holds the claim (a card's
    Retry still checking its provider, a turn paused on its trace card).
    """
    store = controller.store
    session = store._sessions.get(session_id)
    conversation_id = getattr(session, "persisted_conversation_id", None)
    owner = store.dispatch_recovery_for_session(session_id)
    live = owner is not None and (
        owner.in_flight or (owner.runtime_active and not owner.recovery_needed)
    )
    if conversation_id is not None and not live:
        if store._hydrate_dispatch_recovery(session_id, conversation_id) is None:
            return DISPATCH_REFUSAL_OVER_COPY
    if dispatch_held_elsewhere(store, session_id):
        return CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY
    return f"Finish or discard the pending response before {before}."


def unconfirmed_row_copy(
    recovery: ConsoleDispatchRecoveryState | None,
) -> dict[str, str]:
    """The reply row copy of a checkpoint-free owner, keyed by its persisted id.

    AC#6: its card reads "Response was accepted but its delivery wasn't
    confirmed. ..." while the shared state copy says "waiting for dispatch";
    the row reads the card's first sentence instead. Export copy is unchanged.
    """
    copy = {
        ConsoleDispatchRecoveryKind.REMOTE_ACCEPTED: CONSOLE_UNCONFIRMED_ACCEPTED_COPY,
        ConsoleDispatchRecoveryKind.REMOTE_DISPATCH_STARTED: (
            CONSOLE_UNCONFIRMED_STARTED_COPY
        ),
    }.get(getattr(recovery, "kind", None))
    if copy is None or not recovery.assistant_message_id:
        return {}
    return {recovery.assistant_message_id: copy}


def adopt_rows_saved_elsewhere(
    store: Any, session_id: str, conversation_id: str, database: Any
) -> None:
    """Add to this window's tree the rows another window saved after it opened.

    A window that opened the chat before another window's reply began has no
    node for that reply, so its Retry anyway and Discard could not find it
    (PR #3839 review r3). Only the missing rows are read: the parent chains of
    the owner's reply and of the saved cursor's leaf, each up to the first row
    this tree has (review r4: a whole-tree read took seconds on the UI
    thread). They join the tree parents first, built as a chat open builds
    them, and the owner's rows keep their persisted ids (TASK-33662). The view
    then follows the saved cursor as a branch change does.
    """
    from .console_conversation_hydration import console_messages_from_conversation_tree

    nodes = store._nodes_by_session.get(session_id, {})
    native = {
        n.persisted_message_id: n.id for n in nodes.values() if n.persisted_message_id
    }
    recovery = store.dispatch_recovery_for_session(session_id)
    leaf = database.get_conversation_active_cursor(conversation_id)[0]
    rows: list[Mapping[str, Any]] = []  # every read happens before any change
    seen = set(native)
    for start in (getattr(recovery, "assistant_message_id", None), leaf):
        chain, row_id = [], start
        while row_id and row_id not in seen:
            seen.add(row_id)
            row = database.get_message_by_id(row_id)
            if not row or row.get("conversation_id") != conversation_id:
                break
            chain.append(row)
            row_id = row.get("parent_message_id")
        rows.extend(reversed(chain))
    built = {
        message.persisted_message_id: message
        for message in console_messages_from_conversation_tree(
            {"root_threads": [dict(row) for row in rows]}, db=database
        )
    }
    owners = {
        getattr(recovery, "assistant_message_id", None),
        getattr(getattr(recovery, "checkpoint", None), "user_message_id", None),
    } - store._message_session_index.keys()
    row_copy = unconfirmed_row_copy(recovery)
    for row in rows:
        saved_id, saved_parent = str(row["id"]), row.get("parent_message_id")
        node = built.get(saved_id)
        if node is None or node.role.value == "tool":  # transparent, as on open
            native[saved_id] = native.get(saved_parent)
            continue
        added = dataclasses.replace(
            node,
            id=saved_id if saved_id in owners else node.id,
            parent_message_id=saved_parent,
            dispatch_row_copy=row_copy.get(saved_id),
        )
        parent = native.get(saved_parent)
        store._register_tree_node(session_id, added, parent_native_id=parent)
        store._restored_tree_message_ids.add(added.id)
        native[saved_id] = added.id
    current = store._active_leaf_by_session.get(session_id)
    target = native.get(leaf) or current
    if target != current:
        store.invalidate_response_rule_source(session_id, "branch_changed")
    store._apply_active_leaf(session_id, target)


def adopt_missing_reply(store: Any, session_id: str, assistant_message_id: str) -> None:
    """Adopt another window's saved rows when this tree lacks the owner's reply.

    Runs from the liveness poll and again from a card press, so a read that
    fails once costs that press, not a reopen (review r5). Guarded: a poll
    timer must not end the app, and a failed read leaves the tree as it was.
    """
    if assistant_message_id in store._nodes_by_session.get(session_id, {}):
        return
    session = store._sessions.get(session_id)
    conversation_id = getattr(session, "persisted_conversation_id", None)
    database = getattr(getattr(store, "persistence", None), "db", None)
    if conversation_id is None or database is None:
        return
    try:
        adopt_rows_saved_elsewhere(store, session_id, conversation_id, database)
    except Exception as error:  # noqa: BLE001 -- the card still stands
        logger.warning(
            "Console could not adopt another window's saved rows: {}",
            type(error).__name__,
        )


def refresh_dispatch_liveness(store: Any, session_id: str) -> bool:
    """Re-read an owner another window was writing, once that window lets go.

    Returns:
        ``True`` when the owner changed: the writer finished (no owner is left
        and the reply row is reloaded from SQLite) or died (its checkpoint is
        offered for recovery here).
    """
    recovery = store.dispatch_recovery_for_session(session_id)
    if recovery is None or not recovery.held_elsewhere:
        return False
    locks = dispatch_locks_for(store)
    if locks is not None and locks.held_elsewhere(recovery.assistant_message_id):
        return False
    session = store._sessions.get(session_id)
    conversation_id = getattr(session, "persisted_conversation_id", None)
    if conversation_id is None:
        return False
    store._hydrate_dispatch_recovery(session_id, conversation_id)
    database = getattr(store.persistence, "db", None)
    adopt_missing_reply(store, session_id, recovery.assistant_message_id)
    try:
        message = store._message_or_raise(recovery.assistant_message_id)
        row = database.get_message_by_id(
            message.persisted_message_id or message.id
        )
    except Exception:  # noqa: BLE001 -- the card refresh alone still stands
        row = None
    if row and row.get("assistant_generation_state") in _TERMINAL_STATES:
        store._reconcile_terminal_message_from_row(message, row)
        store._recompute_active_path(session_id)
        store._bump_payload_revision(session_id)
    return True
