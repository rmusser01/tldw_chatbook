"""Trace rules for the calls of Edit & resend, Regenerate, Continue and Retry.

ADR-337 amendments 2026-11-26 (owner-approved, TASK-42560) and 2026-11-29
(Retry, TASK-42555 and TASK-33621.171). These actions used to dispatch with
Capture Off, and the next captured send in a chat with project instructions
was refused. Each is now traced as a call of its turn:

- the call's request names its action (its route on the direct path; on the
  agent path the run's route descriptor carries it);
- the call re-records its turn: its replacement starts at the turn's user
  row and is proven like a rewritten tail;
- a Continue's request ends with a provider-only continuation instruction
  after the saved reply it extends; the call belongs to the saved user that
  reply answers;
- the next send replaces the action run's own rows after that user row,
  proven by :func:`after_action_call` and the rewritten tail.

This module reads the ledger only; it writes nothing.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat.console_trace_provenance import (
    TRACED_ACTION_ROUTES,
    ConsoleRequestRoute,
    ProviderArtifactTraceProvenance,
    TraceOmissionReason,
    TraceProvenance,
    TraceProvenanceSource,
    current_turn_source_revision_id,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_trace_service import ConsoleTraceService

#: Durable route identities of a direct-path action call.
ACTION_ROUTE_IDENTITIES = frozenset(route.value for route in TRACED_ACTION_ROUTES)
#: Bound on the calls an action's run may hold after its first call.
_MAX_RUN_CALLS = 256
#: Console's provider-only continuation instruction; the controller's
#: ``CONSOLE_CONTINUE_INSTRUCTION`` (a test pins them equal).
CONTINUE_INSTRUCTION = "Continue and extend the selected message."
#: The actions whose request ends with that instruction: a Continue, and a
#: Regenerate or Retry of a continued reply.
_CONTINUING_ACTIONS = frozenset(
    {
        ConsoleRequestRoute.CONTINUE,
        ConsoleRequestRoute.REGENERATE,
        ConsoleRequestRoute.RETRY,
    }
)


def _saved_row_revision_id(descriptor: TraceProvenance) -> str | None:
    from tldw_chatbook.Chat.console_trace_final_values import (
        rewritten_history_revision_id,
    )

    return rewritten_history_revision_id(descriptor)


def continued_turn_index(
    descriptors: Sequence[TraceProvenance],
    rows: Sequence[Mapping[str, Any]],
    index: int,
    action: ConsoleRequestRoute,
) -> int | None:
    """Return the saved user a continuation instruction at ``index`` answers.

    A Continue (and a Regenerate or Retry of a continued reply) ends its rows with
    Console's provider-only instruction after one or more saved assistant
    replies; the call belongs to the saved user turn those replies answer.

    Args:
        descriptors: The request's message descriptors.
        rows: The request's message rows, aligned with ``descriptors``.
        index: The row after which only project context follows.
        action: The action the call names.

    Returns:
        The user's index, or None when the rows have another shape.
    """
    descriptor = descriptors[index]
    content = rows[index].get("content")
    if not (
        action in _CONTINUING_ACTIONS
        and type(descriptor) is ProviderArtifactTraceProvenance
        and descriptor.source is TraceProvenanceSource.ACTIVE_REQUEST
        and rows[index].get("role") == "user"
        # Prompt mix-ins are composed before it.
        and isinstance(content, str)
        and content.endswith(CONTINUE_INSTRUCTION)
    ):
        return None
    position = index - 1
    while (
        position >= 0
        and rows[position].get("role") == "assistant"
        and _saved_row_revision_id(descriptors[position]) is not None
    ):
        position -= 1
    if (
        position == index - 1
        or position < 0
        or rows[position].get("role") != "user"
        or current_turn_source_revision_id(descriptors[position]) is None
    ):
        return None
    return position


def action_turn_revision_id(
    descriptors: Sequence[TraceProvenance], rows: Sequence[Mapping[str, Any]]
) -> str | None:
    """Return the saved user revision a later call of an action's run carries.

    A tool-loop call or resend of a Continue's run carries the saved reply
    after the user, so its last saved row is that reply, not the turn.
    """
    for descriptor, row in zip(reversed(descriptors), reversed(rows), strict=True):
        if row.get("role") == "user" and (
            revision_id := current_turn_source_revision_id(descriptor)
        ):
            return revision_id
    return None


#: The rows a call appended before the segment's next call boundary.
APPENDED_IN_RUN_SQL = """SELECT surface_node_id FROM console_trace_events
 WHERE segment_id = ? AND event_type = 'surface_append'
   AND sequence > ? AND (? IS NULL OR sequence < ?) ORDER BY sequence"""


@dataclass(frozen=True, slots=True)
class AfterActionCall:
    """The segment's latest call, as one of an action's run that re-recorded
    its turn (ADR-337 amendment 2026-11-26).

    Args:
        latest_call_id: The segment's latest call.
        origin_call_id: Its run's first call, which re-recorded the turn.
        turn_id: The turn's saved user message.
        pin_revision_id: The user revision the first call pinned.
        user_sequence: Surface sequence of the re-recorded user row; every
            later row was written by the run.
        response_revision_id: The latest call's verified saved response, or
            None when the run ended failed with none the trace can name.
        rerecord: For a turn whose latest call bore nothing and whose delivery
            is unknown (``"unknown"``) or failed (``"failed"``), which the
            next send may re-record (ADR-337 amendment 2026-11-30); empty for
            an action's run.
    """

    latest_call_id: str
    origin_call_id: str
    turn_id: str
    pin_revision_id: str
    user_sequence: int
    response_revision_id: str | None
    rerecord: str = ""


def _boundaries(cursor: sqlite3.Cursor, segment_id: str) -> list[tuple[str, int]]:
    return [
        (str(row[0]), int(row[1]))
        for row in cursor.execute(
            "SELECT call_id, sequence FROM console_trace_events "
            "WHERE segment_id = ? AND event_type = 'call_boundary' "
            "ORDER BY sequence DESC LIMIT ?",
            (segment_id, _MAX_RUN_CALLS + 2),
        ).fetchall()
    ]


def _is_turn_row(cursor: sqlite3.Cursor, node_id: str, pin: str) -> int | None:
    node = cursor.execute(
        "SELECT sequence, component_kind, reference_kind, semantic_revision_id "
        "FROM console_trace_surface_nodes WHERE node_id = ?",
        (node_id,),
    ).fetchone()
    if node is None:
        return None
    sequence, kind, reference, revision_id = node
    if reference == "revision" and revision_id == pin:
        return int(sequence)
    if reference == "artifact" and kind in {"active_request", "prompt_mixins"}:
        return int(sequence)
    return None


def _starts_with_user(
    service: ConsoleTraceService, cursor: sqlite3.Cursor, node_id: str
) -> bool:
    node = cursor.execute(
        "SELECT component_kind, reference_kind, semantic_revision_id, "
        "omission_reason_code, artifact_id FROM console_trace_surface_nodes "
        "WHERE node_id = ?",
        (node_id,),
    ).fetchone()
    if node is None:
        return False
    kind, reference, revision_id, omission, artifact_id = node
    if reference == "omission":
        # A chained replacement's final link starts at its placeholders.
        return omission == TraceOmissionReason.REPLACEMENT_CHAIN_LINK.value
    if reference == "artifact":
        # A Continue's instruction is no user row (ADR-337 amendment
        # 2026-11-26, point 3): a send that replaced it is a send
        # (TASK-33621.221).
        # ponytail: read by its stored text only; the request's rule also
        # checks the action and the saved replies before it, which the
        # agent path does not store. A user's own transformed message
        # ending with that text reads as one too (the send after it is then
        # proven by the completed-turn transition, captured all the same),
        # and a PII rule that masks the text makes it a user row (refused).
        artifact = service.repository.get_artifact(cursor, artifact_id or "")
        try:
            content = json.loads(artifact.sanitized_bytes).get("content")
        except (AttributeError, TypeError, ValueError):
            content = None
        return kind in {"active_request", "prompt_mixins"} and not (
            isinstance(content, str) and content.endswith(CONTINUE_INSTRUCTION)
        )
    revision = service.repository.get_semantic_revision(cursor, revision_id)
    return revision is not None and revision.normalized_role == "user"


def after_action_call(
    service: ConsoleTraceService,
    cursor: sqlite3.Cursor,
    *,
    segment_id: str,
    before_call_id: str | None = None,
    rerecord: bool = False,
) -> AfterActionCall | None:
    """Read the segment's latest call as one of a turn-re-recording run.

    The run's first call wrote its turn's user row as the first row of a
    replacement that started at that turn's earlier user row: an action's
    call does. A normal send's user row is appended, or replaces earlier
    project or tool rows, a Continue's instruction, or a deleted message's
    user row (TASK-33621.222); only the last reads as an action's run, and
    the rewritten tail proves the send after it all the same. Every call
    after it belongs to the run, and the latest call is settled.

    Args:
        service: The trace service.
        cursor: Cursor in the caller-owned transaction.
        segment_id: The segment whose latest call is read.
        before_call_id: At dispatch binding, the reserved call: read the call
            directly before it.
        rerecord: Read it instead as the last call of a turn the next send
            may re-record (ADR-337 amendment 2026-11-30): it bore nothing and
            its delivery is unknown, or it failed; its run may be a send's,
            whose first call appended the turn's user row.

    Returns:
        The evidence, or None for any other shape.
    """
    from tldw_chatbook.Chat.console_trace_continuation import (
        failed_stream_fallback_parent,
        run_chains,
    )
    from tldw_chatbook.Chat.console_trace_models import TraceCallState

    boundaries = _boundaries(cursor, segment_id)
    if before_call_id is not None:
        if not boundaries or boundaries[0][0] != before_call_id:
            return None
        boundaries = boundaries[1:]
    while boundaries and service.repository.call_never_sent(cursor, boundaries[0][0]):
        # A refused later call of the run, marked not dispatched before it
        # bound any row (ADR-337 amendment 2026-11-26, point 7).
        boundaries = boundaries[1:]
    if not boundaries:
        return None
    latest = service.repository.get_call(cursor, boundaries[0][0])
    unknown = {TraceCallState.DISPATCH_UNKNOWN, TraceCallState.DISPATCH_STARTED}
    if (
        latest is None
        or (latest.settled_at is None and not (rerecord and latest.state in unknown))
        or latest.state
        not in (
            {TraceCallState.ERROR, *unknown}
            if rerecord
            else {
                TraceCallState.COMPLETE,
                TraceCallState.STOPPED,
                TraceCallState.ERROR,
                TraceCallState.INTERRUPTED,
            }
        )
    ):
        return None
    origin, runs = run_chains(service.repository, cursor, latest.run_id)
    if origin is None or origin.call_sequence != 0 or origin.route_identity not in {
        "agent_first",
        *ACTION_ROUTE_IDENTITIES,
        *(("fresh",) if rerecord else ()),
    }:
        return None
    position = next(
        (index for index, (call_id, _) in enumerate(boundaries) if call_id == origin.call_id),
        None,
    )
    if position is None:
        return None
    pin = cursor.execute(
        "SELECT semantic_revision_id FROM console_trace_events "
        "WHERE call_id = ? AND event_type = 'call_boundary'",
        (origin.call_id,),
    ).fetchall()
    if len(pin) != 1 or pin[0][0] is None:
        return None
    origin_sequence = boundaries[position][1]
    next_sequence = boundaries[position - 1][1] if position else None
    replacements = cursor.execute(
        "SELECT r.start_node_id, r.replacement_node_id "
        "FROM console_trace_events e JOIN console_trace_surface_replacements r "
        "ON r.replacement_id = e.surface_replacement_id "
        "WHERE e.segment_id = ? AND e.event_type = 'surface_replace' "
        "AND e.sequence > ? AND (? IS NULL OR e.sequence < ?) ORDER BY e.sequence",
        (segment_id, origin_sequence, next_sequence, next_sequence),
    ).fetchall()
    user_sequence = next(
        (
            sequence
            for start_id, node_id in replacements
            if (sequence := _is_turn_row(cursor, node_id, pin[0][0]))
            is not None
            # A send's first call may replace the previous turn's context
            # rows with its user row (re-record, 2026-11-30).
            and (rerecord or _starts_with_user(service, cursor, start_id))
        ),
        None,
    )
    if user_sequence is None and rerecord:
        # A send's first call appended its turn's user row.
        user_sequence = next(
            (
                sequence
                for (node_id,) in cursor.execute(
                    APPENDED_IN_RUN_SQL,
                    (segment_id, origin_sequence, next_sequence, next_sequence),
                ).fetchall()
                if (sequence := _is_turn_row(cursor, node_id, pin[0][0]))
                is not None
            ),
            None,
        )
    if user_sequence is None:
        return None
    # Every later call belongs to the run (a llama.cpp resend of one of its
    # calls does too).
    bore = False
    for call_id, _sequence in boundaries[: position + 1]:
        call = service.repository.get_call(cursor, call_id)
        if call is None or (
            call.run_id not in runs
            and getattr(
                failed_stream_fallback_parent(
                    service.repository, cursor, call_id, answered=True
                ),
                "run_id",
                None,
            )
            not in runs
        ):
            return None
        bore |= (
            call.response_started_at is not None
            or service.repository.get_response_link(cursor, call_id) is not None
        )
    if rerecord:
        if bore:
            return None
        return AfterActionCall(
            latest.call_id,
            origin.call_id,
            origin.turn_id,
            pin[0][0],
            user_sequence,
            None,
            "failed" if latest.state is TraceCallState.ERROR else "unknown",
        )
    link = service.repository.get_response_link(cursor, latest.call_id)
    response = (
        link.semantic_revision_id
        if link is not None
        and link.link_kind == "revision"
        and link.verification_outcome == "verified_equal"
        # A failed call's link names a stream's partial reply, which failed
        # and which the next request skips: never a saved reply to carry.
        and latest.state is not TraceCallState.ERROR
        else None
    )
    if (
        bore
        and response is None
        and (link is None or link.link_kind == "revision")
        and latest.state is not TraceCallState.ERROR
    ):
        # A response the trace cannot name proves nothing. A latest call
        # whose response the trace holds as a provider artifact (a tool call
        # after which the run ended: the emergency stop, a breaker, the turn
        # budget) saved no reply, so the run bore none the next send can
        # carry, as when its call failed.
        return None
    return AfterActionCall(
        latest.call_id,
        origin.call_id,
        origin.turn_id,
        pin[0][0],
        user_sequence,
        response,
    )


def earlier_reply(
    cursor: sqlite3.Cursor,
    *,
    segment_id: str,
    turn_id: str,
    origin_call_id: str,
    revision_id: str,
) -> bool:
    """Whether an earlier call of the turn bore this verified saved reply.

    After a Regenerate whose call failed, the reply it would have replaced
    is back on the active path.
    """
    row = cursor.execute(
        "SELECT 1 FROM console_trace_response_links l "
        "JOIN console_trace_calls c ON c.call_id = l.call_id "
        "JOIN console_trace_events e ON e.call_id = c.call_id "
        "AND e.event_type = 'call_boundary' "
        "JOIN console_trace_events o ON o.call_id = ? "
        "AND o.event_type = 'call_boundary' "
        "WHERE c.segment_id = ? AND c.turn_id = ? AND l.link_kind = 'revision' "
        "AND l.verification_outcome = 'verified_equal' "
        "AND l.semantic_revision_id = ? AND e.sequence < o.sequence LIMIT 1",
        (origin_call_id, segment_id, turn_id, revision_id),
    ).fetchone()
    return row is not None


#: Revisions a reply's generation writes (review round 3 of TASK-33621.214).
#: A user's edit writes ``message_update``; the proof never takes one.
_GENERATION_REVISION_REASONS = frozenset(
    {"generation_replace", "dispatch_settlement", "provider_response"}
)


def _earlier_generation_write(cursor: sqlite3.Cursor, revision: Any) -> bool:
    """Whether a generation wrote its message before ``revision``."""
    placeholders = ", ".join("?" for _ in _GENERATION_REVISION_REASONS)
    row = cursor.execute(
        "SELECT 1 FROM console_trace_semantic_revisions "
        "WHERE source_message_id = ? AND revision_sequence < ? "
        f"AND creation_reason IN ({placeholders}) LIMIT 1",
        (
            revision.source_message_id,
            revision.revision_sequence,
            *sorted(_GENERATION_REVISION_REASONS),
        ),
    ).fetchone()
    return row is not None


def emote_stripped_reply(
    repository: Any,
    cursor: sqlite3.Cursor,
    *,
    call_id: str,
    revision_id: str,
) -> bool:
    """Whether a call's sanitized response is this saved reply less its Emote lines.

    A character chat's reply path removes ``Emote:`` directive lines before it
    saves the reply, so settlement cannot verify the reply against the
    response and keeps the response as a sanitized artifact (TASK-33621.214
    made the captured request ask for those lines). This is that verification
    with the one transform the app applied: the saved revision, projected and
    sanitized as settlement projects it, must equal the stored response with
    its directive lines removed, byte for byte. With PII redaction on, the
    saved side is redacted by the ruleset revision the call's policy froze,
    as its artifact was, so the comparison stays exact. Anything else (a
    ruleset that cannot run, a provider-specific response projection, no
    directive removed, any other difference) proves nothing.

    The carried revision must first be the reply the generation wrote, with
    none after it, as the other proofs bind a reply by its revision: two
    texts that differ only inside a redacted span redact alike, so content
    alone would accept a reply the user edited there. Under PII redaction it
    must also be its message's first generation write: a later one (a variant
    swipe, another generation) is not this call's, and redacted content
    cannot tell it apart (review round 4). Without redaction the comparison
    is exact, so such a write is accepted only when it is byte for byte the
    call's response less its directive lines.

    Args:
        repository: The trace repository.
        cursor: Cursor in the caller-owned transaction.
        call_id: The call whose response link is read.
        revision_id: The saved reply the next request carries.

    Returns:
        True when the reply is the call's response less its Emote lines.
    """
    import json

    from tldw_chatbook.Character_Chat.emote_directives import (
        parse_character_emote_directives,
    )
    from tldw_chatbook.Chat.console_semantic_revision import (
        project_semantic_revision_provider_message,
    )
    from tldw_chatbook.Chat.console_trace_custom_pii import (
        redact_pii_value_for_ruleset_revision,
    )
    from tldw_chatbook.Chat.console_trace_models import TraceCallState
    from tldw_chatbook.Chat.console_trace_redaction import CredentialSanitizer
    from tldw_chatbook.Chat.console_trace_settlement import _canonical_bytes

    call = repository.get_call(cursor, call_id)
    link = repository.get_response_link(cursor, call_id)
    revision = repository.get_semantic_revision(cursor, revision_id)
    if (
        revision is None
        or revision.live_message_id is None
        or revision.creation_reason not in _GENERATION_REVISION_REASONS
        or call is None
        or call.state is TraceCallState.ERROR
        or link is None
        or link.link_kind != "artifact"
        or link.artifact_id is None
    ):
        return False
    policy = repository.get_policy(cursor, call.policy_id)
    header = repository.get_request_header(cursor, call.request_header_id or "")
    owner = repository.get_owner(cursor, call.owner_id)
    artifact = repository.get_artifact(cursor, link.artifact_id)
    if (
        policy is None
        or (policy.pii_redaction_enabled and policy.pii_ruleset_revision_id is None)
        or header is None
        or "response_projection" in header.adapter_defaults
        or owner is None
        or owner.conversation_id is None
        or artifact is None
    ):
        return False
    try:
        response = json.loads(artifact.sanitized_bytes)
        content = response.get("content") if isinstance(response, dict) else None
        if not isinstance(content, str):
            return False
        clean = parse_character_emote_directives(content).clean_text
        projected = CredentialSanitizer().sanitize(
            project_semantic_revision_provider_message(
                cursor,
                revision_id=revision_id,
                expected_conversation_id=owner.conversation_id,
                response_call=call,
            )
        )
        if not projected.available:
            return False
        saved = projected.value
        if policy.pii_redaction_enabled:
            if _earlier_generation_write(cursor, revision):
                return False
            # Settlement redacts the canonical response bytes' value.
            redacted = redact_pii_value_for_ruleset_revision(
                json.loads(_canonical_bytes(saved)), policy.pii_ruleset_revision_id
            )
            if not redacted.available:
                return False
            saved = redacted.value
    except Exception:  # noqa: BLE001 -- an unreadable value proves nothing
        return False
    return clean != content and _canonical_bytes(
        {**response, "content": clean}
    ) == _canonical_bytes(saved)


def unanswered_reply(
    cursor: sqlite3.Cursor, *, conversation_id: str, message_id: str
) -> str | None:
    """Return the parent of a reply the next request skips, else None.

    A send's provider outage, or a failed Continue or Edit & resend, leaves
    a failed reply on the active path; the next user hangs off it, and the
    next request skips it. It holds no image, attachment, continuation or
    thinking; it may keep the partial text of a stream that failed, which
    the request skips all the same (ADR-337 amendment 2026-11-26). A reply
    in another state is skipped only when it holds nothing at all: a Stop
    before any response, a crash (amendment 2026-11-30).
    """
    from tldw_chatbook.Chat.console_trace_rewritten_tail import history_parents

    row = cursor.execute(
        "SELECT 1 FROM messages m WHERE id = ? "
        "AND conversation_id = ? AND deleted = 0 AND role = 'assistant' "
        "AND (assistant_generation_state = 'failed' OR coalesce(content, '') = '') "
        "AND image_data IS NULL "
        "AND image_mime_type IS NULL AND provider_continuation_json IS NULL "
        "AND thinking_blocks_json IS NULL AND NOT EXISTS ("
        "SELECT 1 FROM message_attachments a WHERE a.message_id = m.id)",
        (message_id, conversation_id),
    ).fetchone()
    if row is None:
        return None
    return (history_parents(cursor, conversation_id, (message_id,)) or {}).get(
        message_id
    )


__all__ = [
    "ACTION_ROUTE_IDENTITIES",
    "CONTINUE_INSTRUCTION",
    "AfterActionCall",
    "action_turn_revision_id",
    "after_action_call",
    "continued_turn_index",
    "earlier_reply",
    "emote_stripped_reply",
    "unanswered_reply",
]
