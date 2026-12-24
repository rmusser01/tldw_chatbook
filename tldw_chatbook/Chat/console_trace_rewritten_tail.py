"""Durable proof for a rewritten trace surface tail.

ADR-337 amendment 2026-10-27 (TASK-33621.29, TASK-33621.7). Compact now drops
the compacted turns from the provider-visible history, and Edit & resend
answers on a new sibling branch with capture off. Neither records its change
in the trace surface. The next captured send therefore carries a rewrite of
the recorded surface's tail together with the new turn, a shape the planner
otherwise refuses.

This module admits that one shape only when the replacement rows are the
current branch's exact saved history: each row's message is the direct parent
of the next, the last row is the current user, and the oldest row hangs off a
proven anchor (the last retained saved row, the active conversation memory's
boundary, or the conversation root). A run hook's SYSTEM row, the notice of an
automatic turn (TASK-48451), or a request sent to a named agent (TASK-41282),
between two of them is not history (no request carries it) and is passed over.
It reads messages and memory records only; it writes nothing.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

from tldw_chatbook.Chat.console_trace_final_values import (
    RewrittenTailWitness,
    is_image_row,
    rewritten_history_revision_id,
)
from tldw_chatbook.Chat.console_trace_provenance import (
    ProviderArtifactTraceProvenance,
    TraceProvenance,
    TraceProvenanceSource,
    current_turn_source_revision_id,
    is_turn_context_descriptor,
    turn_context_source,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_trace_action_calls import AfterActionCall
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService


def _conversation_id(
    cursor: sqlite3.Cursor, repository: ConsoleTraceRepository, owner_id: str
) -> str | None:
    owner = repository.get_owner(cursor, owner_id)
    return None if owner is None else owner.conversation_id


_PARENTS_SQL = """SELECT id, parent_message_id FROM messages
 WHERE conversation_id = ? AND deleted = 0 AND id IN ({ids})"""
_UNSENT_PARENTS_SQL = (
    _PARENTS_SQL
    + """ AND role || ':' || CASE WHEN json_valid(metadata_json)
  THEN json_extract(metadata_json, '$.origin') END
  IN ('system:hook', 'system:agent_wake', 'system:goal_iteration',
      'user:queued_delegation')"""
)


def history_parents(
    cursor: sqlite3.Cursor, conversation_id: str, message_ids: Sequence[str]
) -> dict[str, str | None] | None:
    """Map each undeleted message to its history parent.

    That is its parent, or the first ancestor past the run hook's SYSTEM rows
    above it: the context a prompt hook printed, the notice that it was
    withheld, and "Send blocked by hook: ...". The notices of automatic turns
    (a finished background agent's, a goal's) and requests sent to a named
    agent are passed over too. No later Main request carries any of them
    (ADR-337 amendments 2026-11-29 and 2026-12-23).

    Args:
        cursor: Cursor in the caller-owned transaction.
        conversation_id: The messages' conversation.
        message_ids: The messages.

    Returns:
        The parents, or None if any message is missing.
    """

    def read(sql: str, ids: Iterable[str]) -> dict[str, str | None]:
        ids = tuple(ids)
        rows = cursor.execute(
            sql.format(ids=",".join("?" for _ in ids)), (conversation_id, *ids)
        ).fetchall()
        return {str(row[0]): row[1] for row in rows}

    parents = read(_PARENTS_SQL, message_ids)
    if len(parents) != len(set(message_ids)):
        return None
    # Most parents are among the messages; the others may be unsent rows, and
    # each round finds the unsent rows directly above the ones it has.
    unsent: dict[str, str | None] = {}
    above = set(parents.values()) - {None, *parents}
    while above:
        found = read(_UNSENT_PARENTS_SQL, above)
        unsent |= found
        above = set(found.values()) - {None, *parents, *unsent}
    for message_id, parent in parents.items():
        passed = set()
        while parent in unsent and parent not in passed:  # a cycle proves nothing
            passed.add(parent)
            parent = unsent[parent]
        parents[message_id] = parent
    return parents


#: A saved generated image: an undeleted assistant message holding one.
GENERATED_IMAGE_SQL = """SELECT m.content FROM messages m
 WHERE m.id = ? AND m.conversation_id = ? AND m.deleted = 0
   AND m.role = 'assistant' AND EXISTS (
     SELECT 1 FROM message_generation_metadata g WHERE g.message_id = m.id)"""


def saved_image_messages(
    cursor: sqlite3.Cursor,
    conversation_id: str,
    rows: Sequence[object],
    *,
    before_id: str,
) -> tuple[tuple[str, ...], str | None] | None:
    """Prove the request's own rows of saved generated images.

    ADR-337 amendment 2026-11-30 (owner decision 10): provider history sends
    a saved generated image as its text only, a provider artifact of the
    request. Walking the saved branch up from ``before_id``, each row (newest
    first) must stand for its history parent: an undeleted assistant message
    of the conversation with generation metadata, whose saved text the row
    carries exactly. The rewritten tail uses it at planning and at binding.

    Args:
        cursor: Cursor in the caller-owned transaction.
        conversation_id: The request's conversation.
        rows: The image rows' provider values, oldest first.
        before_id: The saved message hanging off the newest image.

    Returns:
        The images' messages, oldest first, and the message the oldest hangs
        off; None when a row is not proven.
    """
    found: list[str] = []
    child: str | None = before_id
    for row in reversed(rows):
        parents = history_parents(cursor, conversation_id, (child,))
        child = None if parents is None else parents[child]
        saved = (
            None
            if child is None
            else cursor.execute(GENERATED_IMAGE_SQL, (child, conversation_id)).fetchone()
        )
        if (
            saved is None
            or not isinstance(row, Mapping)
            or dict(row) != {"role": "assistant", "content": saved[0]}
        ):
            return None
        found.insert(0, child)
    parents = history_parents(cursor, conversation_id, (child,))
    return None if parents is None else (tuple(found), parents[child])


def _active_memory_boundary(
    cursor: sqlite3.Cursor, conversation_id: str, message_id: str
) -> bool:
    row = cursor.execute(
        "SELECT 1 FROM console_conversation_memories "
        "WHERE conversation_id = ? AND active = 1 AND boundary_message_id = ? "
        "LIMIT 1",
        (conversation_id, message_id),
    ).fetchone()
    return row is not None


def _chain_messages(
    cursor: sqlite3.Cursor,
    repository: ConsoleTraceRepository,
    *,
    conversation_id: str,
    revision_ids: Sequence[str | Mapping],
    current_turn_id: str,
    replies: int = 0,
    skipped_reply_id: str | None = None,
) -> tuple[list[str], dict[str, str | None]] | None:
    """Resolve revisions to one parent-linked message chain through the user.

    The user ends the chain, or is followed by ``replies`` saved replies (a
    Continue's, TASK-42560; the planner found them as assistant rows, and
    binding compares each row with its saved value). With
    ``skipped_reply_id``, the user hangs off that failed, empty reply, whose
    parent is the row before the user; the request skips it. A row value in
    place of a revision is a saved generated image's row, proven by
    :func:`saved_image_messages` above the next message (TASK-33621.215).
    """
    from tldw_chatbook.Chat.console_trace_action_calls import unanswered_reply

    messages: list[str | None] = []
    for revision_id in revision_ids:
        if not isinstance(revision_id, str):
            messages.append(None)
            continue
        revision = repository.get_semantic_revision(cursor, revision_id)
        if revision is None or revision.source_conversation_id != conversation_id:
            return None
        messages.append(revision.source_message_id)
    end = len(messages) - 1
    while end >= 0:
        start = end
        while start >= 0 and messages[start] is None:
            start -= 1
        if start < end:
            # Rows start+1..end are images, each above the message after it.
            after = messages[end + 1] if end + 1 < len(messages) else None
            found = (
                None
                if after is None
                else saved_image_messages(
                    cursor,
                    conversation_id,
                    revision_ids[start + 1 : end + 1],
                    before_id=after,
                )
            )
            if found is None:
                return None
            messages[start + 1 : end + 1] = found[0]
        end = start - 1
    user = len(messages) - 1 - replies
    if messages[user] != current_turn_id:
        return None
    parents = history_parents(cursor, conversation_id, messages)
    if parents is not None and skipped_reply_id is not None:
        if (
            user < 1
            or parents[messages[user]] != skipped_reply_id
            or unanswered_reply(
                cursor, conversation_id=conversation_id, message_id=skipped_reply_id
            )
            != messages[user - 1]
        ):
            return None
        parents = {**parents, messages[user]: messages[user - 1]}
    if parents is None or any(
        parents[child] != parent for parent, child in zip(messages, messages[1:])
    ):
        return None
    return messages, parents


def _shape(
    incoming: Sequence[TraceProvenance], user_index: int | None
) -> tuple[int, tuple, TraceProvenance | None, int] | None:
    """Split ``incoming`` into (user index, reply, instruction, project count)."""
    project = 0
    while project < len(incoming) and _is_project_row(incoming[-1 - project]):
        project += 1
    if user_index is None:
        return len(incoming) - 1 - project, (), None, project
    if not 0 <= user_index < len(incoming) - project:
        return None
    middle = tuple(incoming[user_index + 1 : len(incoming) - project])
    if not middle:
        return user_index, (), None, project
    instruction = middle[-1]
    if (
        len(middle) < 2
        or type(instruction) is not ProviderArtifactTraceProvenance
        or instruction.source is not TraceProvenanceSource.ACTIVE_REQUEST
    ):
        return None
    return user_index, middle[:-1], instruction, project


def _is_project_row(descriptor: TraceProvenance) -> bool:
    # Project context or a run hook's context (ADR-337 amendment 2026-11-30).
    return is_turn_context_descriptor(descriptor)


def _reply_deleted(cursor: sqlite3.Cursor, revision_id: str) -> bool:
    """Whether the saved message of a revision is deleted."""
    row = cursor.execute(
        "SELECT m.deleted FROM console_trace_semantic_revisions r "
        "JOIN messages m ON m.id = r.source_message_id WHERE r.revision_id = ?",
        (revision_id,),
    ).fetchone()
    return row is not None and bool(row[0])


def _after_action_proof(
    cursor: sqlite3.Cursor,
    *,
    after: AfterActionCall,
    history: Sequence[TraceProvenance],
    removed_start: int | None,
    segment_id: str,
    repository: ConsoleTraceRepository,
) -> bool:
    """Prove the rows a send after an action's run carries before its user.

    The replacement removes only rows the run wrote after its re-recorded
    user row. It may first restore that row's saved source (the run's user
    was a transform). Then it carries the run's verified reply, the run's
    reply saved without its Emote lines (a character chat's Continue,
    TASK-33621.214), or, when the run bore none, nothing or the reply an
    earlier call of the turn bore.
    """
    from tldw_chatbook.Chat.console_trace_action_calls import (
        earlier_reply,
        emote_stripped_reply,
    )

    if removed_start is None or removed_start < after.user_sequence:
        return False
    # The chain proves saved generated images' rows (TASK-33621.215).
    rest = [
        rewritten_history_revision_id(row) for row in history if not is_image_row(row)
    ]
    if removed_start == after.user_sequence:
        if not rest or rest[0] != after.pin_revision_id:
            return False
        rest = rest[1:]
    if after.rerecord:
        return _untraced_replies(cursor, after, rest)
    if after.response_revision_id is not None:
        # The user deleted the run's verified reply (ADR-337 amendment
        # 2026-12-06, owner decision 18; TASK-33621.243): the request no longer
        # carries it. Read again at binding; an edited or replaced reply, or
        # one missing for another reason, still refuses.
        return rest == [after.response_revision_id] or (
            not rest and _reply_deleted(cursor, after.response_revision_id)
        )
    if (
        len(rest) == 1
        and rest[0] is not None
        and emote_stripped_reply(
            repository, cursor, call_id=after.latest_call_id, revision_id=rest[0]
        )
    ):
        return True
    return not rest or (
        len(rest) == 1
        and rest[0] is not None
        and earlier_reply(
            cursor,
            segment_id=segment_id,
            turn_id=after.turn_id,
            origin_call_id=after.origin_call_id,
            revision_id=rest[0],
        )
    )


#: A saved revision's role, and whether a call of the turn bore it.
UNTRACED_REPLY_SQL = """SELECT r.normalized_role, EXISTS (
  SELECT 1 FROM console_trace_calls c JOIN console_trace_response_links l
    ON l.call_id = c.call_id
   WHERE c.turn_id = ? AND l.semantic_revision_id = r.revision_id), EXISTS (
  SELECT 1 FROM console_trace_calls c JOIN console_trace_response_links l
    ON l.call_id = c.call_id
   WHERE c.owner_id = (SELECT owner_id FROM console_trace_calls WHERE call_id = ?)
     AND c.turn_id = ? AND l.link_kind = 'artifact')
  FROM console_trace_semantic_revisions r WHERE r.revision_id = ?"""


def _untraced_replies(
    cursor: sqlite3.Cursor, after: AfterActionCall, rest: Sequence[str | None]
) -> bool:
    """Prove what a re-recorded turn carries after its user row.

    Only the turn's saved replies that no call of it bore (ADR-337 amendment
    2026-11-30): its answer sent without capture. A turn whose last call
    failed carries one; one of unknown delivery may carry none. None when a
    call of the turn bore a response linked only as a sanitized artifact,
    which names no message.
    """
    if after.rerecord == "failed" and not rest:
        return False
    for revision_id in rest:
        row = cursor.execute(
            UNTRACED_REPLY_SQL,
            (after.turn_id, after.latest_call_id, after.turn_id, revision_id),
        ).fetchone()
        if row is None or row[0] != "assistant" or row[1] or row[2]:
            return False
    return True


def build_rewritten_tail_witness(
    cursor: sqlite3.Cursor,
    repository: ConsoleTraceRepository,
    *,
    owner_id: str,
    retained: Sequence[TraceProvenance],
    incoming: Sequence[TraceProvenance],
    current_turn_id: str | None,
    user_index: int | None = None,
    after_action: AfterActionCall | None = None,
    segment_id: str | None = None,
    removed_start: int | None = None,
    policy_id: str | None = None,
    values: Sequence[object] = (),
) -> RewrittenTailWitness | None:
    """Prove that ``incoming`` is the current saved branch after ``retained``.

    Args:
        cursor: Cursor in the caller-owned transaction.
        repository: Trace repository used for owner and revision reads.
        owner_id: Trace owner whose attached conversation holds every row.
        retained: Incoming descriptors that still match the recorded surface,
            in provider order, before the replacement.
        incoming: Descriptors replacing the recorded tail, ending at the
            current user turn (and, below, the call's own rows after it).
        current_turn_id: Saved user message that owns the incoming call.
        user_index: For an action's call (ADR-337 amendment 2026-11-26), the
            current user's position in ``incoming``; the user may be followed
            by a Continue's saved reply and instruction, then project context.
        after_action: For the send after an action's run, that run's
            evidence; the rows may then end with project context.
        segment_id: The call's segment.
        removed_start: First sequence the replacement removes.
        policy_id: The call's frozen disclosure policy.
        values: The provider values of ``retained`` then ``incoming``; a
            saved generated image's row is proven by its value (TASK-33621.215).

    Returns:
        The witness when every row is proven, otherwise None.

    Raises:
        sqlite3.Error: If a revision, message or memory read fails.
    """
    from tldw_chatbook.Chat.console_trace_action_calls import unanswered_reply

    if after_action is not None and (
        removed_start is None
        or removed_start < after_action.user_sequence
        or removed_start == after_action.user_sequence
        and (
            not incoming
            or rewritten_history_revision_id(incoming[0])
            != after_action.pin_revision_id
        )
    ):
        # The replacement reaches before the run's own rows (Compact now, a
        # changed earlier row), or replaces the run's user row with another
        # (a Capture Off Edit & resend of it, or a switch back to its
        # earlier branch): an ordinary rewritten tail, as before.
        after_action = None
    conversation_id = _conversation_id(cursor, repository, owner_id)
    shape = _shape(incoming, user_index)
    if (
        shape is None
        or len(incoming)
        < (1 if user_index is not None or after_action is not None else 2)
        or current_turn_id is None
        or conversation_id is None
        or (user_index is not None and after_action is not None)
    ):
        return None
    position, reply, instruction, project = shape
    kept_image_ids: tuple[str, ...] = ()
    kept_anchor_id = None
    if project or instruction is not None:
        if policy_id is None or any(
            item.policy.policy_id != policy_id
            for item in (*incoming[len(incoming) - project :], instruction)
            if item is not None
        ):
            return None
    history = tuple(incoming[:position])
    if (
        user_index is None
        and after_action is not None
        and (
            segment_id is None
            or not _after_action_proof(
                cursor,
                after=after_action,
                history=history,
                removed_start=removed_start,
                segment_id=segment_id,
                repository=repository,
            )
        )
    ):
        return None
    user_revision_id = current_turn_source_revision_id(incoming[position])
    incoming_values = tuple(values[len(retained) :])
    revision_ids = [
        incoming_values[index]
        if is_image_row(row) and index < min(position, len(incoming_values))
        else rewritten_history_revision_id(row)
        for index, row in enumerate((*history, *reply))
    ]
    if user_revision_id is None or any(item is None for item in revision_ids):
        return None
    chain_ids = (
        *revision_ids[: len(history)],
        user_revision_id,
        *revision_ids[len(history) :],
    )
    chain = _chain_messages(
        cursor,
        repository,
        conversation_id=conversation_id,
        revision_ids=chain_ids,
        current_turn_id=current_turn_id,
        replies=len(reply),
    )
    skipped_reply_id = None
    if (
        chain is None
        and after_action is not None
        and after_action.response_revision_id is None
        and removed_start == after_action.user_sequence
        and len(history) == 1
    ):
        # The run bore nothing and its user was a transform: the request
        # restores the user's saved source, and the new user hangs off the
        # run's failed, empty reply after it, which the request skips.
        parents = history_parents(cursor, conversation_id, (current_turn_id,))
        skipped_reply_id = None if parents is None else parents[current_turn_id]
        chain = (
            None
            if skipped_reply_id is None
            else _chain_messages(
                cursor,
                repository,
                conversation_id=conversation_id,
                revision_ids=chain_ids,
                current_turn_id=current_turn_id,
                skipped_reply_id=skipped_reply_id,
            )
        )
    if chain is None and after_action is None and user_index is None and history:
        # The user hangs off an unanswered reply over the last history row,
        # which the request skips (ADR-337 amendment 2026-12-06, owner decision
        # 17; TASK-33621.242). Binding proves the skip again through the chain.
        parents = history_parents(cursor, conversation_id, (current_turn_id,))
        skipped_reply_id = None if parents is None else parents[current_turn_id]
        chain = (
            None
            if skipped_reply_id is None
            else _chain_messages(
                cursor,
                repository,
                conversation_id=conversation_id,
                revision_ids=chain_ids,
                current_turn_id=current_turn_id,
                skipped_reply_id=skipped_reply_id,
            )
        )
    if chain is None:
        return None
    messages, parents = chain
    anchor = parents[messages[0]]
    kept = [
        index
        for index, row in enumerate(retained)
        if not (
            type(row) is ProviderArtifactTraceProvenance
            and row.source is TraceProvenanceSource.RENDERED_SYSTEM
        )
    ]
    images = 0
    while images < len(kept) and is_image_row(retained[kept[-1 - images]]):
        images += 1
    last_retained = retained[kept[-1 - images]] if images < len(kept) else None
    retained_id = (
        None if last_retained is None else rewritten_history_revision_id(last_retained)
    )
    retained_message = None
    if retained_id is not None:
        revision = repository.get_semantic_revision(cursor, retained_id)
        retained_message = None if revision is None else revision.source_message_id
    if images:
        # The retained prefix ends with saved generated images' rows; they
        # stand between its last saved row and the replacement (TASK-33621.215).
        found = (
            None
            if len(values) < len(retained) or retained_message is None
            else saved_image_messages(
                cursor,
                conversation_id,
                [values[index] for index in kept[len(kept) - images :]],
                before_id=messages[0],
            )
        )
        if found is None or found[1] != retained_message:
            return None
        kept_image_ids, kept_anchor_id = found[0], retained_message
        retained_message = anchor
    unanswered = False
    if anchor is not None and anchor == retained_message:
        memory_anchor = False
    elif (
        anchor is not None
        and retained_message is not None
        and unanswered_reply(
            cursor,
            conversation_id=conversation_id,
            message_id=anchor,
        )
        == retained_message
    ):
        # A reply that failed, or holds nothing, after the last retained row;
        # the request skips it. Any rewritten tail may hang off one (ADR-337
        # amendment 2026-12-03, owner decision 15; TASK-33621.240).
        memory_anchor, unanswered = False, True
    elif anchor is not None and _active_memory_boundary(
        cursor, conversation_id, anchor
    ):
        # The memory reaches the provider as a system message outside the
        # history rows, so the active memory's boundary proves the drop.
        memory_anchor = True
    elif anchor is None and last_retained is None:
        memory_anchor = False
    else:
        return None
    try:
        return RewrittenTailWitness(
            history,
            user_revision_id,
            anchor_message_id=anchor,
            memory_anchor=memory_anchor,
            reply=reply,
            instruction=instruction,
            project_context_count=project,
            after_call_id=None if after_action is None else after_action.latest_call_id,
            after_rerecord=after_action is not None and bool(after_action.rerecord),
            unanswered_anchor=unanswered,
            skipped_reply_id=skipped_reply_id,
            kept_image_ids=kept_image_ids,
            kept_anchor_id=kept_anchor_id,
        )
    except ValueError:
        return None


def validate_rewritten_tail(
    cursor: sqlite3.Cursor,
    repository: ConsoleTraceRepository,
    *,
    owner_id: str,
    witness: RewrittenTailWitness,
    descriptors: Sequence[TraceProvenance],
    current_turn_id: str | None,
    service: ConsoleTraceService | None = None,
    segment_id: str | None = None,
    reserved_call_id: str | None = None,
    removed_start: int | None = None,
    values: Sequence[object] = (),
    kept_values: Sequence[object] = (),
) -> None:
    """Recheck an admitted witness against durable state at final binding.

    Args:
        cursor: Cursor in the dispatch-binding transaction.
        repository: Trace repository used for owner and revision reads.
        owner_id: Trace owner whose attached conversation holds every row.
        witness: Witness admitted at preparation.
        descriptors: Exact descriptors being persisted for the replacement.
        current_turn_id: Saved user message owning the reserved call.
        service: The trace service, to read an action's run again.
        segment_id: The reserved call's segment.
        reserved_call_id: The reserved call being bound.
        removed_start: First sequence the bound replacement removes.
        values: The provider values of ``descriptors``; a saved generated
            image's row is proven again by its value (TASK-33621.215), and
            each turn-context row's marker against its source.
        kept_values: The bound values of the kept rows the witness names as
            saved generated images (``kept_image_ids``), oldest first.

    Raises:
        ValueError: ``rewritten_tail_unavailable`` if any proof no longer holds.
        sqlite3.Error: If a revision, message or memory read fails.
    """
    from tldw_chatbook.Chat.console_trace_action_calls import (
        after_action_call,
        unanswered_reply,
    )

    conversation_id = _conversation_id(cursor, repository, owner_id)
    context = witness.project_context_count
    if (
        not witness.matches_descriptors(tuple(descriptors))
        or (context and len(values) != len(descriptors))
        # Each turn-context row's marker names its artifact's source, as the
        # completed-turn binding checks (ADR-337 amendment 2026-11-30).
        or any(
            not isinstance(value, Mapping)
            or value.get("role") != "user"
            or turn_context_source(value) is not getattr(descriptor, "source", None)
            for descriptor, value in zip(
                descriptors[len(descriptors) - context :],
                values[len(values) - context :],
                strict=True,
            )
        )
        or current_turn_id is None
        or conversation_id is None
    ):
        raise ValueError("rewritten_tail_unavailable")
    if witness.after_call_id is not None:
        after = (
            None
            if service is None or segment_id is None or reserved_call_id is None
            else after_action_call(
                service,
                cursor,
                segment_id=segment_id,
                before_call_id=reserved_call_id,
                rerecord=witness.after_rerecord,
            )
        )
        if (
            after is None
            or after.latest_call_id != witness.after_call_id
            or not _after_action_proof(
                cursor,
                after=after,
                history=witness.history,
                removed_start=removed_start,
                segment_id=segment_id,
                repository=repository,
            )
            or witness.skipped_reply_id is not None
            and after.response_revision_id is not None
        ):
            raise ValueError("rewritten_tail_unavailable")
    if (
        witness.unanswered_anchor
        and unanswered_reply(
            cursor,
            conversation_id=conversation_id,
            message_id=witness.anchor_message_id,
        )
        is None
    ):
        raise ValueError("rewritten_tail_unavailable")
    chain = _chain_messages(
        cursor,
        repository,
        conversation_id=conversation_id,
        revision_ids=(
            *(
                values[index]
                if is_image_row(row) and index < len(values)
                else rewritten_history_revision_id(row)
                for index, row in enumerate(witness.history)
            ),
            witness.user_revision_id,
            *(rewritten_history_revision_id(row) for row in witness.reply),
        ),
        current_turn_id=current_turn_id,
        replies=len(witness.reply),
        skipped_reply_id=witness.skipped_reply_id,
    )
    if chain is None or chain[1][chain[0][0]] != witness.anchor_message_id:
        raise ValueError("rewritten_tail_unavailable")
    if witness.kept_image_ids and (
        saved_image_messages(
            cursor, conversation_id, kept_values, before_id=chain[0][0]
        )
        != (witness.kept_image_ids, witness.kept_anchor_id)
        or history_parents(cursor, conversation_id, (witness.kept_anchor_id,)) is None
    ):
        # Kept images' rows and the saved row they hang off (TASK-33621.215).
        raise ValueError("rewritten_tail_unavailable")
    anchor = witness.anchor_message_id
    if anchor is not None and (
        history_parents(cursor, conversation_id, (anchor,)) is None
        or (
            witness.memory_anchor
            and not _active_memory_boundary(cursor, conversation_id, anchor)
        )
    ):
        raise ValueError("rewritten_tail_unavailable")
