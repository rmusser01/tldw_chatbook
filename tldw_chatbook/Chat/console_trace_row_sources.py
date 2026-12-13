"""Trace sources for Console provider rows the ledger does not own (TASK-33621.2).

The durable Capture-On request gives every provider row a descriptor. A row
that is a saved message's exact value gets that message's saved revision.
Every other row is a provider artifact, and the request aggregate admits an
artifact only under the source its position allows: a leading system row
lands in the ``system`` category (``RENDERED_SYSTEM`` only) or, when marked as
conversation memory, the ``memory`` category; every later row lands in the
history, the active request or a tool loop. Before TASK-33621.2 (and
TASK-33940.3) every unsaved row was called ``ACTIVE_REQUEST``, so any chat
with a system row (a session prompt, a character template, or a seeded
greeting folded into it) failed the aggregate's ``system`` check and every
send was refused before the provider was contacted. A saved image result
failed later: provider history sends it as text only, but its saved revision
projects the image too.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_prepared_request import (
    MEMORY_OWNER_KEY,
    MEMORY_OWNER_VALUE,
    PreparedConsoleRequest,
    freeze_json,
)
from tldw_chatbook.Chat.console_trace_provenance import (
    ProviderArtifactTraceProvenance,
    TraceProvenanceSource,
)
from tldw_chatbook.Provider_Contract.provider_continuation import (
    EPHEMERAL_ORIGIN_KEY,
    RUN_HOOK_CONTEXT_ORIGIN,
)


def run_hook_context_row(context: str) -> dict[str, Any]:
    """Return a UserPromptSubmit hook's context as its own provider row.

    The row follows the user's turn and carries the run-hook origin marker,
    so trace capture records it as that turn's ``hook_context`` component
    (TASK-33620.1.18.1.9). The marker is stripped with every other
    ephemeral origin before the provider sees the row.

    Args:
        context: The hook's captured stdout.

    Returns:
        A user-role row holding exactly ``context``.
    """
    return {
        "role": ConsoleMessageRole.USER.value,
        "content": context,
        EPHEMERAL_ORIGIN_KEY: RUN_HOOK_CONTEXT_ORIGIN,
    }


def is_run_hook_context_row(row: Mapping[str, Any]) -> bool:
    """Whether ``row`` is a run hook's context row (:func:`run_hook_context_row`).

    Args:
        row: A provider row, with its internal annotations.

    Returns:
        True for a user row carrying the run-hook origin marker.
    """
    return (
        row.get(EPHEMERAL_ORIGIN_KEY) == RUN_HOOK_CONTEXT_ORIGIN
        and row.get("role") == ConsoleMessageRole.USER.value
    )


def unsaved_trace_artifact_source(
    row: Mapping[str, Any], *, is_last: bool
) -> TraceProvenanceSource:
    """Label one provider row that has no saved revision, by its role.

    TASK-33940.3 introduced this mapping (the voice-capture builder's) for
    both durable builders; it lives here so one module owns every unsaved
    row's source.

    Args:
        row: The provider-visible row.
        is_last: Whether the row is the request's final (active) row.

    Returns:
        The artifact source its request category accepts.
    """
    role = row.get("role")
    if is_run_hook_context_row(row):
        return TraceProvenanceSource.HOOK_CONTEXT
    if is_last:
        return TraceProvenanceSource.ACTIVE_REQUEST
    if role == ConsoleMessageRole.SYSTEM.value:
        return TraceProvenanceSource.RENDERED_SYSTEM
    if role == ConsoleMessageRole.TOOL.value:
        return TraceProvenanceSource.TOOL_RESULT
    if role == ConsoleMessageRole.ASSISTANT.value and row.get("tool_calls"):
        return TraceProvenanceSource.TOOL_CALL
    return TraceProvenanceSource.ACTIVE_REQUEST


def unsaved_row_sources(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[TraceProvenanceSource, ...]:
    """Return the artifact source each provider row takes when it is unsaved.

    Args:
        rows: The final provider rows, in request order.

    Returns:
        One source per row, matching the category the request aggregate puts
        the row in: leading system rows are rendered system context (or
        conversation memory, when marked as memory); a system row after the
        first non-system row is history; every other row is labelled by its
        role (:func:`unsaved_trace_artifact_source`).
    """
    system = ConsoleMessageRole.SYSTEM.value
    leading = 0
    while leading < len(rows) and rows[leading].get("role") == system:
        leading += 1
    last = len(rows) - 1
    return tuple(
        (
            TraceProvenanceSource.CONVERSATION_MEMORY
            if row.get(MEMORY_OWNER_KEY) == MEMORY_OWNER_VALUE
            else TraceProvenanceSource.RENDERED_SYSTEM
        )
        if index < leading
        else TraceProvenanceSource.ACTIVE_REQUEST
        if row.get("role") == system
        else unsaved_trace_artifact_source(row, is_last=index == last)
        for index, row in enumerate(rows)
    )


def saved_message_id(message: object, row: Mapping[str, Any]) -> str | None:
    """Return the saved id a provider row may be admitted under, if any.

    A saved revision projects every image its message holds. Provider history
    sends only the images its budget admits, and never an assistant's image
    result, so a row that leaves an image out is not the saved revision's
    value. Admitting it as one fails the dispatch-surface check
    (``surface_prefix_mismatch``) on every later send.

    Args:
        message: The live Console message the row was built from.
        row: The provider row as it will be sent.

    Returns:
        The message's persisted id, or None when the row omits saved media.
    """
    attachments = getattr(message, "attachments", None) or ()
    content = row.get("content")
    sent = (
        sum(
            1
            for part in content
            if isinstance(part, Mapping) and part.get("type") == "image_url"
        )
        if isinstance(content, list)
        else 0
    )
    if sent < len(attachments):
        return None
    return getattr(message, "persisted_message_id", None)


def with_conversation_memory(
    request: PreparedConsoleRequest | None,
    before: Sequence[Mapping[str, Any]],
    after: Sequence[Mapping[str, Any]],
) -> PreparedConsoleRequest | None:
    """Carry a compaction memory into a frozen Capture-On request (TASK-46519).

    The plain provider path freezes its traced request when the turn commits;
    the memory preflight runs later and replaces whole units with memory rows:
    the oldest ones (Compact now, Automatic, Ask's Compact and send) or a range
    (Summarize from here). This removes those units from ``request`` and joins
    the memory to the leading rendered-system row, the way a single-preamble
    provider receives it (``_serialize_messages``) and the agent path sends
    it. The trace then records the row as its rendered-system value and the
    rest as a rewritten tail that hangs off the memory's boundary (ADR-337,
    2026-10-27 amendment).

    The removed units are the history rows whose saved message the preflight
    left out, matched by message id, not by content: a chat that repeats an
    exchange word for word must lose the replaced copies, not the first equal
    ones. The kept rows must then equal the frozen ones by role and content.

    Args:
        request: The request frozen at commit; None for a Capture-Off send.
        before: The rows the memory preflight was given, with message ids.
        after: The rows it produced: the memory, then the rows it kept.

    Returns:
        The request with the memory, or ``request`` unchanged when ``after``
        carries no text memory, the request leads with anything but at most
        one rendered-system row, or the left-out rows are not one contiguous
        run of whole units whose removal leaves exactly the kept rows. These
        shapes are TASK-46521.
    """
    from tldw_chatbook.Chat.console_chat_controller import NATIVE_MESSAGE_ID_KEY

    memory = [row for row in after if row.get(MEMORY_OWNER_KEY) == MEMORY_OWNER_VALUE]
    provenance = None if request is None else request.provenance
    if (
        request is None
        or provenance is None
        or not memory
        or request.memory
        or len(request.system) > 1
        or any(
            type(row.get("content")) is not str for row in (*request.system, *memory)
        )
        or any(
            type(item) is not ProviderArtifactTraceProvenance
            or item.source is not TraceProvenanceSource.RENDERED_SYSTEM
            for item in provenance.system
        )
    ):
        return request

    def leading(rows: Sequence[Mapping[str, Any]]) -> int:
        count = 0
        while count < len(rows) and rows[count].get("role") == "system":
            count += 1
        return count

    def shape(rows: Sequence[Mapping[str, Any]]) -> list[tuple[Any, Any]]:
        return [(row.get("role"), freeze_json(row.get("content"))) for row in rows]

    units = request.compactable
    history = before[leading(before) : -1]  # the units' rows; the current user last
    ids = [row.get(NATIVE_MESSAGE_ID_KEY) for row in history]
    if len(ids) != sum(len(unit.messages) for unit in units) or any(
        type(item) is not str for item in ids
    ):
        return request
    kept_ids = {row.get(NATIVE_MESSAGE_ID_KEY) for row in after}
    removed, offset = [], 0
    for unit in units:
        gone = {
            item not in kept_ids for item in ids[offset : offset + len(unit.messages)]
        }
        if len(gone) != 1:  # a unit is removed whole or kept whole
            return request
        removed.append(gone.pop())
        offset += len(unit.messages)
    run = [index for index, gone in enumerate(removed) if gone]
    if not run or run != list(range(run[0], run[-1] + 1)):
        return request
    start, stop = run[0], run[-1] + 1
    tail = shape(
        [row for unit in (*units[:start], *units[stop:]) for row in unit.messages]
        + list(request.active_request[:1])
    )
    if shape(after[leading(after) :])[: len(tail)] != tail:
        return request
    parts = [
        text
        for row in (*request.system, *memory)
        if (text := str(row["content"]).strip())
    ]
    system = {
        **(request.system or ({"role": "system"},))[0],
        "content": "\n\n".join(parts),
    }
    return replace(
        request,
        system=(system,),
        compactable=units[:start] + units[stop:],
        provenance=replace(
            provenance,
            system=provenance.system
            or (
                ProviderArtifactTraceProvenance(
                    TraceProvenanceSource.RENDERED_SYSTEM, provenance.capture_policy
                ),
            ),
            compactable=provenance.compactable[:start] + provenance.compactable[stop:],
        ),
    )


__all__ = [
    "is_run_hook_context_row",
    "run_hook_context_row",
    "saved_message_id",
    "unsaved_row_sources",
    "unsaved_trace_artifact_source",
    "with_conversation_memory",
]
