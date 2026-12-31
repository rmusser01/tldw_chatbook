"""Transaction-scoped semantic revision coordination for canonical messages."""

from __future__ import annotations

import base64
import json
import re
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, cast

from tldw_chatbook.Chat.attachment_metadata import is_raster_image
from tldw_chatbook.Chat.console_trace_custom_pii import (
    custom_pii_ruleset_for_revision,
    redact_pii_value_for_ruleset_revision,
)
from tldw_chatbook.Chat.console_trace_models import new_opaque_id
from tldw_chatbook.Backup_Recovery.models import _TraceReadBudget
from tldw_chatbook.Chat.console_trace_redaction import (
    BUILTIN_PII_RULESET_REVISION_ID,
    CREDENTIAL_FILTER_VERSION,
    CREDENTIAL_SANITIZER_UNAVAILABLE,
    PII_DETECTOR_UNAVAILABLE,
    READABLE_CREDENTIAL_FILTER_VERSIONS,
    CredentialSanitizationResult,
    CredentialSanitizer,
    PIIRedactionSpan,
    apply_frozen_pii_masks,
)
from tldw_chatbook.Chat.console_trace_repository import (
    ConsoleTraceRepository,
    SemanticRevisionRecord,
    TraceCallRecord,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.chachanotes_attachments import primary_name_sql


_TOKEN_CHARS = re.compile(r"[^a-z0-9]+")
_MUTATION_OPERATIONS = frozenset(
    {
        "locator_retire",
        "message_update",
        "message_delete",
        "attachment_insert",
        "attachment_update",
        "attachment_delete",
    }
)
_INTERNAL_ENVELOPE_KEYS = frozenset(
    {"message_id", "conversation_id", "parent_message_id"}
)
_TRACE_REDACTION_POLICY_UNSUPPORTED = "trace_redaction_policy_unsupported"
TRACE_RESPONSE_PII_FIELD_PREFIX = "response:typed-thinking-v1:"


def _split_file_data(
    envelope: dict[str, object],
) -> tuple[dict[str, object], list[object]]:
    """Take the base64 file bytes out of a message envelope (TASK-63733).

    ``_message_envelope`` encoded them, so there is no text in them to filter:
    the filters refused over 1,000,000 characters, and the PII rules took half
    a minute on a 300 KB picture.
    """
    attachments = cast("list[dict[str, object]]", envelope["attachments"])
    return (
        {
            **envelope,
            "image_data_base64": None,
            "attachments": [{**item, "data_base64": None} for item in attachments],
        },
        [envelope["image_data_base64"], *(item["data_base64"] for item in attachments)],
    )


def _join_file_data(envelope: object, data: list[object]) -> dict[str, object] | None:
    """Put back what ``_split_file_data`` took out.

    None when a custom PII rule masked one of the field names, so that the
    envelope can no longer be read.
    """
    if not data or not isinstance(envelope, dict) or "image_data_base64" not in envelope:
        return None
    attachments = envelope.get("attachments")
    if (
        not isinstance(attachments, list)
        or len(attachments) != len(data) - 1
        or any(not isinstance(item, dict) or "data_base64" not in item for item in attachments)
    ):
        return None
    return {
        **envelope,
        "image_data_base64": data[0],
        "attachments": [
            {**item, "data_base64": value}
            for item, value in zip(attachments, data[1:], strict=True)
        ],
    }


def project_semantic_revision_provider_message(
    cursor: sqlite3.Cursor,
    *,
    revision_id: str,
    expected_conversation_id: str,
    policy_id: str | None = None,
    response_call: TraceCallRecord | None = None,
    _read_budget: _TraceReadBudget | None = None,
) -> dict[str, object]:
    """Project a live or policy-materialized revision to provider-message shape.

    The ownership check precedes the content read. The complete canonical
    semantic envelope is decoded before projection so malformed sidecars or a
    mismatched live locator cannot be mistaken for the referenced revision.
    A response call selects only its explicit frozen response profile; ordinary
    request projections and historical calls without that profile stay unchanged.
    """

    repository = ConsoleTraceRepository()
    revision = repository.get_semantic_revision(cursor, revision_id)
    if revision is None or revision.source_conversation_id != expected_conversation_id:
        raise ValueError("revision_owner_mismatch")
    if revision.live_message_id is None:
        if policy_id is None:
            raise ValueError("revision_owner_mismatch")
        binding = repository.get_revision_policy_binding(
            cursor,
            revision_id=revision_id,
            policy_id=policy_id,
        )
        if binding is None or binding.artifact_id is None:
            raise ValueError("semantic_revision_materialization_unavailable")
        artifact = repository.get_artifact(cursor, binding.artifact_id)
        if artifact is None:
            raise ValueError("semantic_revision_materialization_unavailable")
        try:
            if _read_budget is not None:
                _read_budget.json(artifact.sanitized_bytes)
            envelope = json.loads(artifact.sanitized_bytes)
        except (TypeError, ValueError, UnicodeError) as exc:
            raise ValueError("semantic_revision_materialization_unavailable") from exc
        if not isinstance(envelope, dict):
            raise ValueError("semantic_revision_materialization_unavailable")
        return _project_revision_response_envelope(
            cursor,
            revision,
            envelope,
            response_call,
            **({"_read_budget": _read_budget} if _read_budget is not None else {}),
        )
    envelope = SemanticRevisionCoordinator._message_envelope(
        cursor,
        revision.live_message_id,
        **({"_read_budget": _read_budget} if _read_budget is not None else {}),
    )
    if (
        envelope["message_id"] != revision.source_message_id
        or envelope["conversation_id"] != expected_conversation_id
    ):
        raise ValueError("semantic_revision_locator_mismatch")
    return _project_revision_response_envelope(
        cursor,
        revision,
        envelope,
        response_call,
        **({"_read_budget": _read_budget} if _read_budget is not None else {}),
    )


def local_thinking_response_source_formats(
    provider: object, model: object
) -> list[str] | None:
    """Return the closed parser formats for a supported local response profile."""
    if (
        not isinstance(provider, str)
        or provider not in {"llama_cpp", "local_llamacpp", "vllm", "local_vllm"}
        or not isinstance(model, str)
        or not model.strip()
    ):
        return None
    return (
        ["start_anchored_think"]
        if "kimi" in model.lower()
        else ["start_anchored_think", "reasoning_content"]
    )


def _project_revision_response_envelope(
    cursor: sqlite3.Cursor,
    revision: SemanticRevisionRecord,
    envelope: dict[str, object],
    call: TraceCallRecord | None,
    _read_budget: _TraceReadBudget | None = None,
) -> dict[str, object]:
    projected = _project_revision_envelope(
        revision,
        envelope,
        **({"_read_budget": _read_budget} if _read_budget is not None else {}),
    )
    if call is None:
        return projected
    repository = ConsoleTraceRepository()
    header = repository.get_request_header(
        cursor,
        call.request_header_id or "",
        **({"_read_budget": _read_budget} if _read_budget is not None else {}),
    )
    profile = (
        None if header is None else header.adapter_defaults.get("response_projection")
    )
    if profile is None:
        return projected
    if (
        not isinstance(profile, Mapping)
        or type(profile.get("version")) is not int
        or profile["version"] not in {1, 2}
        or set(profile)
        != {
            "version",
            "thinking_stream_disposition",
            "thinking_round_trip_version",
            "provider",
            "model",
            "protocol",
            "source_format" if profile["version"] == 1 else "source_formats",
        }
        or type(profile["thinking_round_trip_version"]) is not int
        or profile["thinking_round_trip_version"] != 1
        or profile["thinking_stream_disposition"] not in {"displayable", "proprietary"}
        or profile["provider"] != call.provider_name
        or profile["model"] != call.model_name
        or profile["protocol"] not in {"chat_completions", "responses"}
        or revision.normalized_role != "assistant"
    ):
        raise ValueError("response_projection_unavailable")
    if profile["version"] == 1:
        expected_format = (
            "start_anchored_think"
            if profile["thinking_stream_disposition"] == "displayable"
            else "reasoning_content"
        )
        if profile["source_format"] != expected_format:
            raise ValueError("response_projection_unavailable")
        source_formats = [expected_format]
    else:
        source_formats = local_thinking_response_source_formats(
            profile["provider"], profile["model"]
        )
        if (
            profile["thinking_stream_disposition"] != "displayable"
            or source_formats is None
            or type(profile["source_formats"]) is not tuple
            or profile["source_formats"] != tuple(source_formats)
        ):
            raise ValueError("response_projection_unavailable")
    raw_thinking = envelope.get("thinking_blocks")
    if raw_thinking is None:
        return projected
    from tldw_chatbook.Provider_Contract.thinking_blocks import (
        DisplayableThinkingBlock,
        ProprietaryThinkingBlock,
        parse_thinking_blocks_json,
    )

    if _read_budget is not None:
        # JSON encoding plus the native typed sidecar decode and selected views.
        _read_budget.value(raw_thinking, text_copies=3)
    thinking = parse_thinking_blocks_json(json.dumps(raw_thinking, allow_nan=False))
    if any(block.round_ordinal > call.call_sequence for block in thinking.blocks):
        raise ValueError("response_thinking_round_mismatch")
    blocks = tuple(
        block for block in thinking.blocks if block.round_ordinal == call.call_sequence
    )
    if not blocks:
        return projected
    expected_status = {
        "complete": "complete",
        "stopped": "stopped",
        "error": "failed",
        "interrupted": "failed",
    }.get(call.outcome or call.state.value)
    if len(blocks) != 1:
        raise ValueError("response_thinking_round_mismatch")
    block = blocks[0]
    if (
        not isinstance(
            block,
            DisplayableThinkingBlock
            if profile["thinking_stream_disposition"] == "displayable"
            else ProprietaryThinkingBlock,
        )
        or block.status != expected_status
        or any(
            getattr(block, key) != profile[key]
            for key in ("provider", "model", "protocol")
        )
        or block.source_format not in source_formats
    ):
        raise ValueError("response_thinking_source_mismatch")
    evidence = {
        "provider": block.provider,
        "model": block.model,
        "protocol": block.protocol,
        "source_format": block.source_format,
    }
    if isinstance(block, DisplayableThinkingBlock):
        projected["thinking"] = [{**evidence, "text": block.text}]
    else:
        projected["proprietary_thinking_evidence"] = [evidence]
    return projected


def _trace_attachment_sql(
    cursor: sqlite3.Cursor, read_budget: _TraceReadBudget | None
) -> str:
    """Captured trace readers may be looking at an older, unmigrated partition."""
    if read_budget is None:
        return primary_name_sql(CharactersRAGDB._CURRENT_SCHEMA_VERSION)
    stamp = cursor.execute(
        "SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema'"
    ).fetchone()
    if stamp is None or type(stamp[0]) is not int:
        raise ValueError("semantic_revision_schema_unavailable")
    return primary_name_sql(stamp[0])


def project_semantic_revision_provider_messages(
    cursor: sqlite3.Cursor,
    *,
    revision_ids: tuple[str, ...],
    expected_conversation_id: str,
    _read_budget: _TraceReadBudget | None = None,
) -> dict[str, dict[str, object]]:
    """Batch-project a bounded revision set without per-reference SQL reads."""

    if not revision_ids:
        return {}
    if len(revision_ids) > 256 or len(set(revision_ids)) != len(revision_ids):
        raise ValueError("semantic_revision_batch")
    if _read_budget is not None:
        _read_budget.container(len(revision_ids) * 6)
    placeholders = ",".join("?" for _ in revision_ids)
    revision_rows = cursor.execute(
        f"""SELECT revision_id, source_conversation_id, source_message_id,
                   revision_sequence, normalized_role, content_kind,
                   creation_reason, predecessor_revision_id, live_message_id,
                   live_locator_retired_at
              FROM console_trace_semantic_revisions
             WHERE revision_id IN ({placeholders})""",
        revision_ids,
    ).fetchall()
    revisions = {str(row[0]): SemanticRevisionRecord(*row) for row in revision_rows}
    if len(revisions) != len(revision_ids) or any(
        revision.source_conversation_id != expected_conversation_id
        or revision.live_message_id is None
        for revision in revisions.values()
    ):
        raise ValueError("revision_owner_mismatch")
    message_ids = tuple(
        cast(str, revisions[revision_id].live_message_id)
        for revision_id in revision_ids
    )
    message_placeholders = ",".join("?" for _ in message_ids)
    message_rows = cursor.execute(
        f"""SELECT id, conversation_id, parent_message_id, sender, role, content,
                   image_data, image_mime_type, provider_continuation_json,
                   thinking_blocks_json, assistant_generation_state,
                   {_trace_attachment_sql(cursor, _read_budget)}
              FROM messages
             WHERE id IN ({message_placeholders})""",
        message_ids,
    ).fetchall()
    attachments: dict[str, list[dict[str, object]]] = {
        message_id: [] for message_id in message_ids
    }
    for row in cursor.execute(
        f"""SELECT message_id, position, data, mime_type, display_name
              FROM message_attachments
             WHERE message_id IN ({message_placeholders})
             ORDER BY message_id, position""",
        message_ids,
    ):
        if _read_budget is not None:
            _read_budget.base64(row[2])
            _read_budget.container(4)
        attachments[str(row[0])].append(
            {
                "position": int(row[1]),
                "data_base64": base64.b64encode(bytes(row[2])).decode("ascii"),
                "mime_type": row[3],
                "display_name": row[4],
            }
        )
    envelopes: dict[str, dict[str, object]] = {}
    for row in message_rows:
        message_id = str(row[0])
        image_data = row[6]
        if _read_budget is not None:
            _read_budget.value(row)
            if image_data is not None:
                _read_budget.base64(image_data)
        envelopes[message_id] = {
            "message_id": message_id,
            "conversation_id": row[1],
            "parent_message_id": row[2],
            "sender": row[3],
            "role": row[4],
            "content": row[5],
            "image_data_base64": (
                None
                if image_data is None
                else base64.b64encode(bytes(image_data)).decode("ascii")
            ),
            "image_mime_type": row[7],
            **({"attachment_display_name": row[11]} if row[11] else {}),
            "provider_continuation": _decode_optional_json(
                row[8],
                **({"_read_budget": _read_budget} if _read_budget is not None else {}),
            ),
            "thinking_blocks": _decode_optional_json(
                row[9],
                **({"_read_budget": _read_budget} if _read_budget is not None else {}),
            ),
            "assistant_generation_state": row[10],
            "attachments": attachments[message_id],
        }
    result: dict[str, dict[str, object]] = {}
    for revision_id in revision_ids:
        revision = revisions[revision_id]
        envelope = envelopes.get(cast(str, revision.live_message_id))
        if (
            envelope is None
            or envelope["message_id"] != revision.source_message_id
            or envelope["conversation_id"] != expected_conversation_id
        ):
            raise ValueError("semantic_revision_locator_mismatch")
        result[revision_id] = _project_revision_envelope(
            revision,
            envelope,
            **({"_read_budget": _read_budget} if _read_budget is not None else {}),
        )
    return result


def project_semantic_revision_trace_message(
    cursor: sqlite3.Cursor,
    *,
    revision_id: str,
    expected_conversation_id: str,
    policy_id: str,
    response_call: TraceCallRecord | None = None,
    _read_budget: _TraceReadBudget | None = None,
) -> dict[str, object]:
    """Project one canonical revision through its immutable trace masks.

    This trace-only reader never changes the canonical message row. Safe and
    Full viewers call the same function because disclosure profile cannot
    bypass a capture-time credential or PII mask.

    Args:
        cursor: Caller-owned transaction cursor used for all reads.
        revision_id: Opaque semantic revision to project.
        expected_conversation_id: Conversation that must own the revision.
        policy_id: Frozen trace policy whose credential and PII masks apply.
        response_call: Optional exact call selecting its frozen response projection
            and response mask domain; omitted for ordinary request messages.

    Returns:
        A provider-message mapping safe for trace disclosure.

    Raises:
        ValueError: If ownership, materialization, or frozen masks cannot be
            validated against the requested source and policy.
    """

    repository = ConsoleTraceRepository()
    policy = repository.get_policy(cursor, policy_id)
    revision = repository.get_semantic_revision(cursor, revision_id)
    if (
        policy is None
        or revision is None
        or revision.source_conversation_id != expected_conversation_id
    ):
        raise ValueError("revision_owner_mismatch")
    binding = repository.get_revision_policy_binding(
        cursor,
        revision_id=revision_id,
        policy_id=policy_id,
    )
    if binding is not None and binding.omission_reason_code is not None:
        return {
            "role": revision.normalized_role,
            "content": f"[{binding.omission_reason_code}]",
        }
    projected = project_semantic_revision_provider_message(
        cursor,
        revision_id=revision_id,
        expected_conversation_id=expected_conversation_id,
        policy_id=policy_id,
        response_call=response_call,
        **({"_read_budget": _read_budget} if _read_budget is not None else {}),
    )
    # TASK-39123: a stored older policy's frozen PII spans index the projection
    # of its own credential version, so they apply to that one; the current
    # masks then go on top, below. Every other read uses the current masks.
    legacy_spans = (
        policy.pii_redaction_enabled
        and revision.live_message_id is not None
        and policy.credential_filter_version != CREDENTIAL_FILTER_VERSION
        and policy.credential_filter_version in READABLE_CREDENTIAL_FILTER_VERSIONS
    )
    credential_projection = CredentialSanitizer(
        version=(
            policy.credential_filter_version
            if legacy_spans
            else CREDENTIAL_FILTER_VERSION
        )
    ).sanitize(
        projected,
        **({"_read_budget": _read_budget} if _read_budget is not None else {}),
    )
    if not credential_projection.available or not isinstance(
        credential_projection.value, dict
    ):
        return {
            "role": revision.normalized_role,
            "content": f"[{CREDENTIAL_SANITIZER_UNAVAILABLE}]",
        }
    projected = credential_projection.value
    if not policy.pii_redaction_enabled or revision.live_message_id is None:
        return projected
    rows = repository.read_source_redaction_spans(
        cursor,
        policy_id=policy_id,
        semantic_revision_id=revision_id,
        artifact_id=None,
        **({"_read_budget": _read_budget} if _read_budget is not None else {}),
    )
    by_path: dict[str, list[PIIRedactionSpan]] = {}
    response_header = (
        None
        if response_call is None
        else repository.get_request_header(
            cursor,
            response_call.request_header_id or "",
            **({"_read_budget": _read_budget} if _read_budget is not None else {}),
        )
    )
    response_masks = (
        response_header is not None
        and "response_projection" in response_header.adapter_defaults
    )
    for row in rows:
        is_response_mask = row.field_path.startswith(TRACE_RESPONSE_PII_FIELD_PREFIX)
        if is_response_mask != response_masks:
            continue
        if row.outcome != "applied":
            raise ValueError("redaction_span_unavailable")
        field_path = row.field_path.removeprefix(TRACE_RESPONSE_PII_FIELD_PREFIX)
        if _read_budget is not None:
            _read_budget.container(6)
        by_path.setdefault(field_path, []).append(
            PIIRedactionSpan(
                row.start_codepoint,
                row.end_codepoint,
                row.category,
                row.rule_id,
                row.detector_version,
            )
        )
    masked = apply_frozen_pii_masks(
        projected,
        by_path,
        widen_over_newer_keys=legacy_spans,
        **({"_read_budget": _read_budget} if _read_budget is not None else {}),
    )
    if not isinstance(masked, dict):
        raise ValueError("semantic_revision_materialization_unavailable")
    if legacy_spans:
        remasked = CredentialSanitizer().sanitize(
            masked,
            **({"_read_budget": _read_budget} if _read_budget is not None else {}),
        )
        if not remasked.available or not isinstance(remasked.value, dict):
            return {
                "role": revision.normalized_role,
                "content": f"[{CREDENTIAL_SANITIZER_UNAVAILABLE}]",
            }
        masked = remasked.value
    return masked


def project_semantic_revision_trace_tool_fields(
    cursor: sqlite3.Cursor, *, revision_id: str, expected_conversation_id: str,
    policy_id: str, max_source_bytes: int = 65_536,
) -> dict[str, object]:
    """Project a plain tool result under its immutable policy, without media reads.

    Unsupported or oversized envelopes remain unavailable rather than being
    reconstructed through the provider-facing (unmasked) read path.
    """
    if type(max_source_bytes) is not int or not 1 <= max_source_bytes <= 65_536:
        raise ValueError("report source byte limit")
    repo = ConsoleTraceRepository()
    revision = repo.get_semantic_revision(cursor, revision_id)
    policy = repo.get_policy(cursor, policy_id)
    if revision is None or policy is None or revision.source_conversation_id != expected_conversation_id:
        raise ValueError("report revision owner or policy unavailable")
    unavailable = {"unavailable": "governed_tool_field_unavailable"}
    if revision.normalized_role not in {"tool", "tool_result"}:
        return unavailable
    binding = repo.get_revision_policy_binding(cursor, revision_id=revision_id, policy_id=policy_id)
    if binding is not None and binding.omission_reason_code:
        return unavailable
    if revision.live_message_id is None:
        # Materialized revisions can contain multimodal envelopes; do not use
        # their broad canonical reconstruction as a tool-only fallback.
        return unavailable
    row = cursor.execute(
        """SELECT conversation_id, id,
                  CASE WHEN length(CAST(content AS BLOB)) <= ? THEN content ELSE NULL END
             FROM messages WHERE id = ?""", (max_source_bytes, revision.live_message_id),
    ).fetchone()
    if row is None or row[0] != expected_conversation_id or row[1] != revision.source_message_id:
        raise ValueError("report revision locator mismatch")
    if not isinstance(row[2], str):
        return unavailable
    # Frozen offsets index the credential projection used when they were written.
    version = (
        policy.credential_filter_version
        if policy.pii_redaction_enabled
        else CREDENTIAL_FILTER_VERSION
    )
    if version not in READABLE_CREDENTIAL_FILTER_VERSIONS:
        return unavailable
    projected = CredentialSanitizer(version=version).sanitize(
        {"role": revision.normalized_role, "content": row[2]}
    )
    if not projected.available or not isinstance(projected.value, dict):
        return unavailable
    value = projected.value
    if policy.pii_redaction_enabled:
        masks: dict[str, list[PIIRedactionSpan]] = {}
        for span in repo.read_source_redaction_spans(
            cursor, policy_id=policy_id, semantic_revision_id=revision_id, artifact_id=None,
        ):
            if span.field_path.startswith(TRACE_RESPONSE_PII_FIELD_PREFIX):
                continue
            if span.outcome != "applied":
                return unavailable
            masks.setdefault(span.field_path, []).append(PIIRedactionSpan(
                span.start_codepoint, span.end_codepoint, span.category, span.rule_id, span.detector_version,
            ))
        if not masks:
            return unavailable
        legacy_spans = version != CREDENTIAL_FILTER_VERSION
        value = apply_frozen_pii_masks(
            value, masks, widen_over_newer_keys=legacy_spans
        )
        if legacy_spans:
            remasked = CredentialSanitizer().sanitize(value)
            if not remasked.available:
                return unavailable
            value = remasked.value
    if not isinstance(value, dict) or not isinstance(value.get("content"), str):
        return unavailable
    return {"result": value["content"]}


def project_semantic_revision_provider_continuations(
    cursor: sqlite3.Cursor,
    *,
    revision_ids: tuple[str, ...],
    expected_conversation_id: str,
    _read_budget: _TraceReadBudget | None = None,
) -> dict[str, object]:
    """Batch-project canonical continuation sidecars owned by saved revisions."""

    if not revision_ids:
        return {}
    if len(revision_ids) > 256 or len(set(revision_ids)) != len(revision_ids):
        raise ValueError("semantic_revision_batch")
    if _read_budget is not None:
        _read_budget.container(len(revision_ids) * 3)
    placeholders = ",".join("?" for _ in revision_ids)
    rows = cursor.execute(
        f"""SELECT r.revision_id, r.source_conversation_id,
                   r.source_message_id, r.live_message_id,
                   m.id, m.conversation_id, m.provider_continuation_json
              FROM console_trace_semantic_revisions AS r
              JOIN messages AS m ON m.id = r.live_message_id
             WHERE r.revision_id IN ({placeholders})""",
        revision_ids,
    ).fetchall()
    by_id = {str(row[0]): row for row in rows}
    result: dict[str, object] = {}
    for revision_id in revision_ids:
        row = by_id.get(revision_id)
        if (
            row is None
            or row[1] != expected_conversation_id
            or row[2] != row[3]
            or row[3] != row[4]
            or row[5] != expected_conversation_id
        ):
            raise ValueError("revision_owner_mismatch")
        continuation = _decode_optional_json(
            row[6],
            **({"_read_budget": _read_budget} if _read_budget is not None else {}),
        )
        if continuation is None:
            raise ValueError("semantic_continuation_unavailable")
        result[revision_id] = continuation
    return result


def _project_revision_envelope(
    revision: SemanticRevisionRecord,
    envelope: dict[str, object],
    _read_budget: _TraceReadBudget | None = None,
) -> dict[str, object]:
    if _read_budget is not None:
        # Provider URL concatenation, media containers, and returned message.
        _read_budget.value(envelope)
    content: object = envelope["content"]
    media: list[dict[str, object]] = []
    primary = envelope["image_data_base64"]
    file_labels = []
    if isinstance(primary, str) and not is_raster_image(
        envelope["image_mime_type"] or "image/png"
    ):
        file_labels.append(
            f"[Attached file: {envelope.get('attachment_display_name') or envelope['image_mime_type']}]"
        )
    elif isinstance(primary, str):
        media.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": (
                        f"data:{envelope['image_mime_type'] or 'image/png'};"
                        f"base64,{primary}"
                    )
                },
            }
        )
    attachments = envelope["attachments"]
    if not isinstance(attachments, list):
        raise ValueError("semantic_message_unavailable")
    for attachment in attachments:
        if not isinstance(attachment, dict):
            raise ValueError("semantic_message_unavailable")
        if not is_raster_image(attachment.get("mime_type") or "image/png"):
            file_labels.append(
                f"[Attached file: {attachment.get('display_name') or attachment['mime_type']}]"
            )
            continue
        media.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": (
                        f"data:{attachment.get('mime_type') or 'image/png'};"
                        f"base64,{attachment['data_base64']}"
                    )
                },
            }
        )
    if file_labels:
        content = "\n".join(filter(None, [content, *file_labels]))
    if media:
        content = ([{"type": "text", "text": content}] if content else []) + media
    return {"role": revision.normalized_role, "content": content}


class TraceCredentialSanitizer(Protocol):
    """Minimal sanitizer seam used by the transaction coordinator."""

    def sanitize(self, value: object) -> CredentialSanitizationResult:
        """Return a credential-filtered result for trace persistence."""


@dataclass(frozen=True, slots=True)
class SemanticMutationResult:
    """Ledger identities produced, or no identities for an untracked no-op."""

    previous_revision_id: str | None
    current_revision_id: str | None
    replacement_id: str | None
    materialized_policy_ids: tuple[str, ...]
    deleted: bool


class SemanticRevisionCoordinator:
    """Preserve semantic history around caller-owned canonical mutations."""

    def __init__(
        self,
        db: CharactersRAGDB,
        *,
        repository: ConsoleTraceRepository | None = None,
        sanitizer: TraceCredentialSanitizer | None = None,
    ) -> None:
        self.db = db
        self.repository = repository or ConsoleTraceRepository()
        self._sanitizer = sanitizer or CredentialSanitizer()

    def ensure_current_revision(
        self,
        cursor: sqlite3.Cursor,
        *,
        message_id: str,
        creation_reason: str = "legacy_reference",
    ) -> SemanticRevisionRecord:
        """Return or lazily create digest-free metadata for a live message."""

        self._require_transaction(cursor)
        return self._ensure_current_revision(
            cursor,
            message_id,
            creation_reason=creation_reason,
            advance_epoch=True,
        )

    def _ensure_current_revision(
        self,
        cursor: sqlite3.Cursor,
        message_id: str,
        *,
        creation_reason: str,
        advance_epoch: bool,
    ) -> SemanticRevisionRecord:
        existing = self._current_revision(cursor, message_id)
        if existing is not None:
            return existing
        message = self._message_envelope(cursor, message_id)
        return self._create_initial_revision(
            cursor,
            message_id=message_id,
            envelope=message,
            creation_reason=creation_reason,
            advance_epoch=advance_epoch,
        )

    def _create_initial_revision(
        self,
        cursor: sqlite3.Cursor,
        *,
        message_id: str,
        envelope: dict[str, object],
        creation_reason: str,
        advance_epoch: bool,
    ) -> SemanticRevisionRecord:
        """Create revision zero from a captured pre-mutation envelope."""

        normalized_role = self._token(str(envelope["role"]), "message")
        reason = self._token(creation_reason, "legacy_reference")
        if advance_epoch:
            return self.repository.ensure_semantic_revision(
                cursor,
                source_conversation_id=str(envelope["conversation_id"]),
                source_message_id=message_id,
                revision_sequence=0,
                normalized_role=normalized_role,
                content_kind=self._content_kind(envelope),
                creation_reason=reason,
                live_message_id=message_id,
            )
        revision_id = new_opaque_id()
        cursor.execute(
            """INSERT INTO console_trace_semantic_revisions(
                   revision_id, source_conversation_id, source_message_id,
                   revision_sequence, normalized_role, content_kind,
                   creation_reason, live_message_id)
                 VALUES (?, ?, ?, 0, ?, ?, ?, ?)""",
            (
                revision_id,
                str(envelope["conversation_id"]),
                message_id,
                normalized_role,
                self._content_kind(envelope),
                reason,
                message_id,
            ),
        )
        created = self.repository.get_semantic_revision(cursor, revision_id)
        assert created is not None
        return created

    def mutate_message(
        self,
        cursor: sqlite3.Cursor,
        *,
        message_id: str,
        creation_reason: str,
        mutate: Callable[[sqlite3.Cursor], object] | None = None,
        hard_delete: bool = False,
    ) -> SemanticMutationResult:
        """Preserve policies, mutate once, and append lineage atomically.

        The caller owns an active write transaction, preferably opened with
        ``transaction(immediate=True)``. This method uses a nested savepoint for
        its atomic sub-boundary but never commits or rolls back the caller's
        transaction.
        """

        self._require_transaction(cursor)
        if hard_delete == (mutate is not None):
            raise ValueError("choose exactly one mutation operation")
        savepoint = f"semantic_mutation_{new_opaque_id().replace('-', '')}"
        cursor.execute(f"SAVEPOINT {savepoint}")
        try:
            result = self._mutate_message(
                cursor,
                message_id=message_id,
                creation_reason=creation_reason,
                mutate=mutate,
                hard_delete=hard_delete,
            )
        except BaseException:
            cursor.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            cursor.execute(f"RELEASE SAVEPOINT {savepoint}")
            raise
        cursor.execute(f"RELEASE SAVEPOINT {savepoint}")
        return result

    def _mutate_message(
        self,
        cursor: sqlite3.Cursor,
        *,
        message_id: str,
        creation_reason: str,
        mutate: Callable[[sqlite3.Cursor], object] | None,
        hard_delete: bool,
    ) -> SemanticMutationResult:
        """Run one semantic mutation inside the method-local savepoint."""

        current = self._current_revision(cursor, message_id)
        old_envelope = self._message_envelope(cursor, message_id)
        authorization = self.db._semantic_mutation_authorization_for_coordinator(
            cursor.connection
        )
        with authorization._authorize(
            message_id=message_id,
            operations=_MUTATION_OPERATIONS,
        ):
            if hard_delete:
                if current is None:
                    current = self._create_initial_revision(
                        cursor,
                        message_id=message_id,
                        envelope=old_envelope,
                        creation_reason="legacy_reference",
                        advance_epoch=False,
                    )
                policy_ids = self._reachable_policy_ids(cursor, current.revision_id)
                self._materialize_policies(
                    cursor,
                    revision_id=current.revision_id,
                    policy_ids=policy_ids,
                    envelope=old_envelope,
                )
                retired_at = self._retire_live_locator(cursor, current.revision_id)
                cursor.execute("DELETE FROM messages WHERE id = ?", (message_id,))
                if cursor.rowcount != 1:
                    raise RuntimeError("semantic_message_delete_failed")
                new_envelope = None
            else:
                assert mutate is not None
                mutate(cursor)
                authorization._assert_current_transaction()
                new_envelope = self._message_envelope(cursor, message_id)
                if new_envelope == old_envelope:
                    revision_id = None if current is None else current.revision_id
                    return SemanticMutationResult(
                        previous_revision_id=revision_id,
                        current_revision_id=revision_id,
                        replacement_id=None,
                        materialized_policy_ids=(),
                        deleted=False,
                    )
                if current is None:
                    current = self._create_initial_revision(
                        cursor,
                        message_id=message_id,
                        envelope=old_envelope,
                        creation_reason="legacy_reference",
                        advance_epoch=False,
                    )
                policy_ids = self._reachable_policy_ids(cursor, current.revision_id)
                self._materialize_policies(
                    cursor,
                    revision_id=current.revision_id,
                    policy_ids=policy_ids,
                    envelope=old_envelope,
                )
                retired_at = self._retire_live_locator(cursor, current.revision_id)

        assert current is not None
        next_revision = self._append_successor_revision(
            cursor,
            current=current,
            creation_reason=creation_reason,
            envelope=new_envelope,
            retired_at=retired_at,
        )
        replacement_id = self._append_surface_replacement(
            cursor,
            previous_revision_id=current.revision_id,
            current_revision_id=next_revision.revision_id,
            hard_delete=hard_delete,
        )
        self._advance_epoch_once(cursor)
        return SemanticMutationResult(
            previous_revision_id=current.revision_id,
            current_revision_id=next_revision.revision_id,
            replacement_id=replacement_id,
            materialized_policy_ids=policy_ids,
            deleted=hard_delete,
        )

    @staticmethod
    def _require_transaction(cursor: sqlite3.Cursor) -> None:
        if not cursor.connection.in_transaction:
            raise RuntimeError("caller_transaction_required")

    def _current_revision(
        self, cursor: sqlite3.Cursor, message_id: str
    ) -> SemanticRevisionRecord | None:
        row = cursor.execute(
            """
            SELECT revision_id, source_conversation_id, source_message_id,
                   revision_sequence, normalized_role, content_kind,
                   creation_reason, predecessor_revision_id, live_message_id,
                   live_locator_retired_at
              FROM console_trace_semantic_revisions
             WHERE live_message_id = ?
            """,
            (message_id,),
        ).fetchone()
        return None if row is None else SemanticRevisionRecord(*row)

    @staticmethod
    def _message_envelope(
        cursor: sqlite3.Cursor,
        message_id: str,
        *,
        _read_budget: _TraceReadBudget | None = None,
    ) -> dict[str, object]:
        row = cursor.execute(
            f"""
            SELECT id, conversation_id, parent_message_id, sender, role, content,
                   image_data, image_mime_type, provider_continuation_json,
                   thinking_blocks_json, assistant_generation_state,
                   {_trace_attachment_sql(cursor, _read_budget)}
              FROM messages
             WHERE id = ?
            """,
            (message_id,),
        ).fetchone()
        if row is None:
            raise ValueError("semantic_message_unavailable")
        if _read_budget is not None:
            _read_budget.value(row)
        attachments = []
        for item in cursor.execute(
            """SELECT position, data, mime_type, display_name
                 FROM message_attachments WHERE message_id = ? ORDER BY position""",
            (message_id,),
        ):
            if _read_budget is not None:
                _read_budget.base64(item[1])
                _read_budget.container(4)
            attachments.append(
                {
                    "position": int(item[0]),
                    "data_base64": base64.b64encode(bytes(item[1])).decode("ascii"),
                    "mime_type": item[2],
                    "display_name": item[3],
                }
            )
        image_data = row[6]
        if _read_budget is not None and image_data is not None:
            _read_budget.base64(image_data)
        return {
            "message_id": row[0],
            "conversation_id": row[1],
            "parent_message_id": row[2],
            "sender": row[3],
            "role": row[4],
            "content": row[5],
            "image_data_base64": (
                None
                if image_data is None
                else base64.b64encode(bytes(image_data)).decode("ascii")
            ),
            "image_mime_type": row[7],
            **({"attachment_display_name": row[11]} if row[11] else {}),
            "provider_continuation": _decode_optional_json(
                row[8],
                **({"_read_budget": _read_budget} if _read_budget is not None else {}),
            ),
            "thinking_blocks": _decode_optional_json(
                row[9],
                **({"_read_budget": _read_budget} if _read_budget is not None else {}),
            ),
            "assistant_generation_state": row[10],
            "attachments": attachments,
        }

    @staticmethod
    def _content_kind(envelope: dict[str, object]) -> str:
        if envelope["image_data_base64"] is not None or envelope["attachments"]:
            return "multimodal"
        if envelope["provider_continuation"] is not None:
            return "tool"
        return "text"

    @staticmethod
    def _token(value: str, fallback: str) -> str:
        token = _TOKEN_CHARS.sub("_", value.strip().lower()).strip("_")
        return (token or fallback)[:64].rstrip("_")

    @staticmethod
    def _reachable_policy_ids(
        cursor: sqlite3.Cursor, revision_id: str
    ) -> tuple[str, ...]:
        rows = cursor.execute(
            """
            WITH RECURSIVE revision_descendants(node_id) AS (
              SELECT node_id
                FROM console_trace_surface_nodes
               WHERE semantic_revision_id = ?
              UNION
              SELECT child.node_id
                FROM revision_descendants AS predecessor
                JOIN console_trace_surface_nodes AS child
                  ON child.predecessor_node_id = predecessor.node_id
            )
            SELECT DISTINCT call.policy_id
              FROM revision_descendants AS descendant
              JOIN console_trace_calls AS call
                ON call.surface_node_id = descendant.node_id
            UNION
            SELECT DISTINCT call.policy_id
              FROM console_trace_response_links AS link
              JOIN console_trace_calls AS call ON call.call_id = link.call_id
             WHERE link.semantic_revision_id = ?
            UNION
            SELECT policy_id
              FROM console_trace_revision_bindings
             WHERE revision_id = ?
            ORDER BY 1
            """,
            (revision_id, revision_id, revision_id),
        ).fetchall()
        return tuple(str(row[0]) for row in rows)

    def _materialize_policies(
        self,
        cursor: sqlite3.Cursor,
        *,
        revision_id: str,
        policy_ids: tuple[str, ...],
        envelope: dict[str, object],
    ) -> None:
        pending = []
        for policy_id in policy_ids:
            if (
                cursor.execute(
                    """
                    SELECT 1 FROM console_trace_revision_bindings
                     WHERE revision_id = ? AND policy_id = ?
                    """,
                    (revision_id, policy_id),
                ).fetchone()
                is not None
            ):
                continue
            policy = self.repository.get_policy(cursor, policy_id)
            if policy is None:
                raise RuntimeError("trace_policy_unavailable")
            pending.append(policy)
        if not pending:
            return
        supported = tuple(
            policy
            for policy in pending
            # TASK-39123: stored older policies still bind; what they
            # materialize carries the current masks.
            if policy.credential_filter_version in READABLE_CREDENTIAL_FILTER_VERSIONS
            and (
                (
                    not policy.pii_redaction_enabled
                    and policy.pii_ruleset_revision_id is None
                )
                or (
                    policy.pii_redaction_enabled
                    and (
                        policy.pii_ruleset_revision_id
                        == BUILTIN_PII_RULESET_REVISION_ID
                        or (
                            policy.pii_ruleset_revision_id is not None
                            and custom_pii_ruleset_for_revision(
                                policy.pii_ruleset_revision_id
                            )
                            is not None
                        )
                    )
                )
            )
        )
        for policy in pending:
            if policy in supported:
                continue
            cursor.execute(
                """
                INSERT INTO console_trace_revision_bindings(
                  revision_id, policy_id, binding_outcome,
                  omission_reason_code
                ) VALUES (?, ?, 'omission', ?)
                """,
                (
                    revision_id,
                    policy.policy_id,
                    _TRACE_REDACTION_POLICY_UNSUPPORTED,
                ),
            )
        if not supported:
            return
        provider_envelope, file_data = _split_file_data(
            {
                key: value
                for key, value in envelope.items()
                if key not in _INTERNAL_ENVELOPE_KEYS
            }
        )
        result = self._sanitizer.sanitize(provider_envelope)
        detector_matches = result.detector_version == CREDENTIAL_FILTER_VERSION
        # Each turn has its own policy, but few differ in how they mask PII.
        copies: dict[
            str | None, tuple[str | None, dict[str, list[PIIRedactionSpan]], str | None]
        ] = {}
        for policy in supported:
            if not result.available or not detector_matches:
                omission_reason = (
                    result.omission_reason_code
                    if detector_matches
                    else _TRACE_REDACTION_POLICY_UNSUPPORTED
                )
                cursor.execute(
                    """INSERT INTO console_trace_revision_bindings(
                           revision_id, policy_id, binding_outcome,
                           omission_reason_code)
                         VALUES (?, ?, 'omission', ?)""",
                    (
                        revision_id,
                        policy.policy_id,
                        omission_reason or _TRACE_REDACTION_POLICY_UNSUPPORTED,
                    ),
                )
                continue
            ruleset_id = (
                policy.pii_ruleset_revision_id if policy.pii_redaction_enabled else None
            )
            if ruleset_id not in copies:
                copies[ruleset_id] = self._store_message_copy(
                    cursor, result.value, file_data, ruleset_id
                )
            artifact_id, spans_by_path, omission_reason = copies[ruleset_id]
            if artifact_id is None:
                cursor.execute(
                    """INSERT INTO console_trace_revision_bindings(
                           revision_id, policy_id, binding_outcome,
                           omission_reason_code)
                         VALUES (?, ?, 'omission', ?)""",
                    (revision_id, policy.policy_id, omission_reason),
                )
                continue
            for field_path, spans in sorted(spans_by_path.items()):
                self.repository.ensure_redaction_spans(
                    cursor,
                    policy_id=policy.policy_id,
                    semantic_revision_id=None,
                    artifact_id=artifact_id,
                    field_path=field_path,
                    spans=spans,
                )
            cursor.execute(
                """INSERT INTO console_trace_revision_bindings(
                       revision_id, policy_id, binding_outcome, artifact_id)
                     VALUES (?, ?, 'artifact', ?)""",
                (revision_id, policy.policy_id, artifact_id),
            )

    def _store_message_copy(
        self,
        cursor: sqlite3.Cursor,
        projected: object,
        file_data: list[object],
        ruleset_id: str | None,
    ) -> tuple[str | None, dict[str, list[PIIRedactionSpan]], str | None]:
        """Store one filtered copy for every policy that masks PII alike.

        Args:
            cursor: Cursor in the caller-owned transaction.
            projected: The envelope after the credential filter, without files.
            file_data: The file bytes ``_split_file_data`` took out.
            ruleset_id: The policies' PII ruleset, or None without redaction.

        Returns:
            The artifact id and its masks by field path, or None and the
            reason the copy is omitted.
        """
        spans_by_path: dict[str, list[PIIRedactionSpan]] = {}
        if ruleset_id is not None:
            redaction = redact_pii_value_for_ruleset_revision(projected, ruleset_id)
            if not redaction.available:
                return (
                    None,
                    {},
                    redaction.omission_reason_code or PII_DETECTOR_UNAVAILABLE,
                )
            projected = redaction.value
            for item in redaction.field_redactions:
                spans_by_path.setdefault(item.field_path, []).append(item.span)
        joined = _join_file_data(projected, file_data)
        if joined is None:
            return None, {}, PII_DETECTOR_UNAVAILABLE
        artifact = self.repository.store_sanitized_artifact(
            cursor,
            sanitized_bytes=json.dumps(
                joined,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8"),
            media_type="application/vnd.tldw.semantic-message+json",
            normalization_version="semantic-envelope-v1",
        )
        return artifact.artifact_id, spans_by_path, None

    @staticmethod
    def _retire_live_locator(cursor: sqlite3.Cursor, revision_id: str) -> str:
        retired_at = str(
            cursor.execute("SELECT strftime('%Y-%m-%dT%H:%M:%fZ', 'now')").fetchone()[0]
        )
        update = cursor.execute(
            """
            UPDATE console_trace_semantic_revisions
               SET live_message_id = NULL, live_locator_retired_at = ?
             WHERE revision_id = ? AND live_message_id IS NOT NULL
            """,
            (retired_at, revision_id),
        )
        if update.rowcount != 1:
            raise RuntimeError("semantic_revision_locator_retirement_failed")
        return retired_at

    def _append_successor_revision(
        self,
        cursor: sqlite3.Cursor,
        *,
        current: SemanticRevisionRecord,
        creation_reason: str,
        envelope: dict[str, object] | None,
        retired_at: str,
    ) -> SemanticRevisionRecord:
        revision_id = new_opaque_id()
        if envelope is None:
            role = current.normalized_role
            content_kind = "deleted"
            live_message_id = None
            locator_retired_at = retired_at
        else:
            role = self._token(str(envelope["role"]), "message")
            content_kind = self._content_kind(envelope)
            live_message_id = current.source_message_id
            locator_retired_at = None
        cursor.execute(
            """
            INSERT INTO console_trace_semantic_revisions(
              revision_id, source_conversation_id, source_message_id,
              revision_sequence, normalized_role, content_kind,
              creation_reason, predecessor_revision_id, live_message_id,
              live_locator_retired_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                revision_id,
                current.source_conversation_id,
                current.source_message_id,
                current.revision_sequence + 1,
                role,
                content_kind,
                self._token(creation_reason, "semantic_mutation"),
                current.revision_id,
                live_message_id,
                locator_retired_at,
            ),
        )
        created = self.repository.get_semantic_revision(cursor, revision_id)
        assert created is not None
        return created

    @staticmethod
    def _append_surface_replacement(
        cursor: sqlite3.Cursor,
        *,
        previous_revision_id: str,
        current_revision_id: str,
        hard_delete: bool,
    ) -> str | None:
        old = cursor.execute(
            """
            SELECT node.node_id, node.segment_id, node.sequence
              FROM console_trace_surface_nodes AS node
              JOIN console_trace_owners AS owner
                ON owner.root_segment_id = node.segment_id
             WHERE node.semantic_revision_id = ? AND owner.attached = 1
             ORDER BY node.created_at DESC, node.node_id DESC
             LIMIT 1
            """,
            (previous_revision_id,),
        ).fetchone()
        if old is None:
            return None
        head = cursor.execute(
            """
            SELECT node_id, sequence
              FROM console_trace_surface_nodes
             WHERE segment_id = ?
             ORDER BY sequence DESC
             LIMIT 1
            """,
            (old[1],),
        ).fetchone()
        assert head is not None
        replacement_node_id = new_opaque_id()
        next_node_sequence = int(head[1]) + 1
        if hard_delete:
            cursor.execute(
                """
                INSERT INTO console_trace_surface_nodes(
                  node_id, segment_id, sequence, predecessor_node_id,
                  component_kind, reference_kind, omission_reason_code
                ) VALUES (?, ?, ?, ?, 'message', 'omission', 'message_deleted')
                """,
                (replacement_node_id, old[1], next_node_sequence, head[0]),
            )
        else:
            cursor.execute(
                """
                INSERT INTO console_trace_surface_nodes(
                  node_id, segment_id, sequence, predecessor_node_id,
                  component_kind, reference_kind, semantic_revision_id
                ) VALUES (?, ?, ?, ?, 'message', 'revision', ?)
                """,
                (
                    replacement_node_id,
                    old[1],
                    next_node_sequence,
                    head[0],
                    current_revision_id,
                ),
            )
        replacement_id = new_opaque_id()
        cursor.execute(
            """
            INSERT INTO console_trace_surface_replacements(
              replacement_id, segment_id, predecessor_head_id,
              start_node_id, start_sequence, end_node_id, end_sequence,
              replacement_node_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                replacement_id,
                old[1],
                head[0],
                old[0],
                old[2],
                old[0],
                old[2],
                replacement_node_id,
            ),
        )
        event_sequence = int(
            cursor.execute(
                """
                SELECT COALESCE(MAX(sequence), -1) + 1
                  FROM console_trace_events WHERE segment_id = ?
                """,
                (old[1],),
            ).fetchone()[0]
        )
        cursor.execute(
            """
            INSERT INTO console_trace_events(
              event_id, segment_id, sequence, event_type,
              surface_replacement_id
            ) VALUES (?, ?, ?, 'surface_replace', ?)
            """,
            (new_opaque_id(), old[1], event_sequence, replacement_id),
        )
        return replacement_id

    @staticmethod
    def _advance_epoch_once(cursor: sqlite3.Cursor) -> None:
        update = cursor.execute(
            """
            UPDATE console_trace_graph_epoch
               SET epoch = epoch + 1, updated_at = CURRENT_TIMESTAMP
             WHERE singleton_id = 1
            """
        )
        if update.rowcount != 1:
            raise RuntimeError("graph_epoch_unavailable")


def _decode_optional_json(
    value: object, *, _read_budget: _TraceReadBudget | None = None
) -> object:
    """Decode stored JSON without accepting invalid durable envelopes."""

    if value is None:
        return None
    if type(value) is not str:
        raise ValueError("semantic_envelope_json_invalid")
    try:
        if _read_budget is not None:
            _read_budget.json(value)
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("semantic_envelope_json_invalid") from exc


def install_semantic_coordination() -> None:
    """Install the coordinator into the DB layer's port (idempotent).

    Composition roots call this at startup; importing this module also calls it.
    """
    from tldw_chatbook.DB.transaction_observer import (
        install_semantic_coordinator_factory,
    )

    install_semantic_coordinator_factory(SemanticRevisionCoordinator)


install_semantic_coordination()
