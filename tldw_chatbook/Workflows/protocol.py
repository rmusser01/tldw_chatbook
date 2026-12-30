"""Strict v3 ``workflows.*`` control protocol models & host handler (ADR-385 Step 2).

Mirrored 1:1 by ``shell-rs/src/workflows_protocol.rs`` and pinned by shared golden
fixtures under ``Tests/fixtures/protocol/workflows/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
)
from tldw_chatbook.Workflows.workflows_view_service import (
    AUTHORABLE_STEP_TYPES,
    WORKFLOWS_DRAFT_STATUSES,
    WORKFLOWS_VIEW_MODES,
    WorkflowDetailView,
    WorkflowIssueView,
    WorkflowRevisionRowView,
    WorkflowRunView,
    WorkflowsCapabilitiesView,
    WorkflowsCommandResult,
    WorkflowStepDetailView,
    WorkflowStepFieldView,
    WorkflowStepRowView,
    WorkflowSummaryRowView,
    WorkflowsViewService,
    WorkflowsViewSnapshot,
)

WORKFLOWS_PROTOCOL_SCHEMA_VERSION = 1

MAX_WORKFLOWS_ROWS = 100
MAX_WORKFLOWS_STEPS = 100
MAX_WORKFLOWS_REVISIONS = 100
MAX_WORKFLOWS_ISSUES = 200
MAX_WORKFLOWS_FIELDS = 50
MAX_WORKFLOWS_INPUT_KEYS = 50
MAX_WORKFLOWS_COUNT = 1_000_000
MAX_WORKFLOWS_ID_CHARS = 160
MAX_WORKFLOWS_QUERY_CHARS = 256
MAX_WORKFLOWS_NAME_CHARS = 256
MAX_WORKFLOWS_POINTER_CHARS = 256
MAX_WORKFLOWS_TEXT_BYTES = 1024
MAX_WORKFLOWS_BODY_BYTES = 16_384
_U64_MAX = (1 << 64) - 1
_U32_MAX = (1 << 32) - 1

WORKFLOWS_ACTIONS: frozenset[str] = frozenset(
    {
        "refresh",
        "set_view",
        "set_filter",
        "clear_filters",
        "select_workflow",
        "select_step",
        "move_selection",
        "apply_nav_context",
        "create_workflow",
        "save_revision",
        "discard_draft",
        "validate_draft",
        "add_step",
        "duplicate_step",
        "move_step",
        "delete_step",
        "edit_field",
        "inspect_revision",
        "return_to_draft",
        "copy_inspected_to_head",
        "cancel_run",
        "answer_review",
        "answer_effect",
    }
)
WORKFLOWS_STATUSES: frozenset[str] = frozenset({"ok", "declined", "error"})
WORKFLOWS_SEVERITIES: frozenset[str] = frozenset({"information", "warning", "error"})
WORKFLOWS_DIRECTIONS: frozenset[str] = frozenset({"up", "down"})
WORKFLOWS_FIELD_VALUE_TYPES: frozenset[str] = frozenset(
    {"string", "integer", "boolean", "object", "array"}
)


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value)


def _has_disallowed_multiline_control_chars(value: str) -> bool:
    for ch in value:
        code = ord(ch)
        if code in (0x09, 0x0A, 0x0D):
            continue
        if code < 0x20 or 0x7F <= code <= 0x9F:
            return True
    return False


def _clip_utf8_bytes(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return encoded.decode("utf-8")
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _sanitize_single_line(value: str, *, max_bytes: int = MAX_WORKFLOWS_TEXT_BYTES) -> str:
    cleaned = "".join(
        " " if ch in ("\n", "\r", "\t") else ch
        for ch in value
        if not (ord(ch) < 0x20 and ch not in ("\n", "\r", "\t"))
        and not (0x7F <= ord(ch) <= 0x9F)
    )
    return _clip_utf8_bytes(cleaned, max_bytes)


def _sanitize_id(
    value: str, *, max_chars: int = MAX_WORKFLOWS_ID_CHARS, fallback: str = ""
) -> str:
    cleaned = _sanitize_single_line(value, max_bytes=max_chars * 4)[:max_chars]
    return cleaned if cleaned else fallback


def _sanitize_query(value: str, *, max_chars: int = MAX_WORKFLOWS_QUERY_CHARS) -> str:
    return _sanitize_single_line(value, max_bytes=max_chars * 4)[:max_chars]


def _sanitize_multiline(value: str, *, max_bytes: int = MAX_WORKFLOWS_BODY_BYTES) -> str:
    cleaned = "".join(
        ch
        for ch in value
        if ch in ("\n", "\r", "\t")
        or (ord(ch) >= 0x20 and not (0x7F <= ord(ch) <= 0x9F))
    )
    return _clip_utf8_bytes(cleaned, max_bytes)


def _validate_envelope(message: ControlMessage, expected_type: str) -> Mapping[str, Any]:
    if message.version != CONTROL_PROTOCOL_VERSION:
        raise ControlProtocolError("unsupported_version")
    if message.message_type != expected_type:
        raise ControlProtocolError("unexpected_message_type")
    if not isinstance(message.payload, Mapping):
        raise ControlProtocolError("invalid_payload")
    return message.payload


def _require_exact_keys(
    payload: Any,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    *,
    non_object_code: str = "invalid_payload",
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ControlProtocolError(non_object_code)
    keys = frozenset(payload.keys())
    if not required.issubset(keys):
        raise ControlProtocolError("missing_payload_field")
    if keys - (required | optional):
        raise ControlProtocolError("unknown_payload_field")
    return payload


def _validate_bool(value: Any, *, err_code: str = "invalid_payload_field") -> bool:
    if type(value) is not bool:
        raise ControlProtocolError(err_code)
    return value


def _validate_int(
    value: Any,
    *,
    min_value: int = 0,
    max_value: int = _U64_MAX,
    err_code: str = "invalid_payload_field",
) -> int:
    if type(value) is not int or value < min_value or value > max_value:
        raise ControlProtocolError(err_code)
    return value


def _validate_enum(
    value: Any,
    allowed: tuple[str, ...] | frozenset[str],
    *,
    err_code: str = "invalid_payload_field",
) -> str:
    if type(value) is not str:
        raise ControlProtocolError("invalid_payload_field")
    if value not in allowed:
        raise ControlProtocolError(err_code)
    return value


def _encode_utf8_or_raise(value: str, err_code: str) -> bytes:
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ControlProtocolError(err_code) from exc


def _validate_id(
    value: Any,
    *,
    allow_empty: bool = False,
    err_code: str = "invalid_payload_field",
) -> str:
    if type(value) is not str:
        raise ControlProtocolError(err_code)
    _encode_utf8_or_raise(value, err_code)
    if not value:
        if allow_empty:
            return ""
        raise ControlProtocolError(err_code)
    if len(value) > MAX_WORKFLOWS_ID_CHARS or _has_control_chars(value):
        raise ControlProtocolError(err_code)
    return value


def _validate_text(
    value: Any,
    *,
    max_bytes: int = MAX_WORKFLOWS_TEXT_BYTES,
    allow_multiline: bool = False,
    err_code: str = "invalid_payload_field",
) -> str:
    if type(value) is not str:
        raise ControlProtocolError(err_code)
    if len(_encode_utf8_or_raise(value, err_code)) > max_bytes:
        raise ControlProtocolError(err_code)
    if allow_multiline:
        if _has_disallowed_multiline_control_chars(value):
            raise ControlProtocolError(err_code)
    elif _has_control_chars(value):
        raise ControlProtocolError(err_code)
    return value


def _validate_query(value: Any) -> str:
    if type(value) is not str:
        raise ControlProtocolError("invalid_payload_field")
    _encode_utf8_or_raise(value, "invalid_workflows_query")
    if len(value) > MAX_WORKFLOWS_QUERY_CHARS or _has_control_chars(value):
        raise ControlProtocolError("invalid_workflows_query")
    return value


def _validate_pointer(value: Any) -> str:
    if type(value) is not str:
        raise ControlProtocolError("invalid_payload_field")
    _encode_utf8_or_raise(value, "invalid_payload_field")
    if (
        not value
        or not value.startswith("/")
        or len(value) > MAX_WORKFLOWS_POINTER_CHARS
        or _has_control_chars(value)
    ):
        raise ControlProtocolError("invalid_payload_field")
    return value


# -- Snapshot Serialization & Deserialization --------------------------------


def _serialize_snapshot_payload(snapshot: WorkflowsViewSnapshot) -> dict[str, Any]:
    wf_rows: list[dict[str, Any]] = [
        {
            "workflow_id": _sanitize_id(r.workflow_id, fallback="wf-unknown"),
            "head_revision_id": _sanitize_id(r.head_revision_id),
            "name": _sanitize_single_line(r.name),
            "step_count": min(max(0, int(r.step_count)), MAX_WORKFLOWS_COUNT),
            "is_dirty": bool(r.is_dirty),
            "is_selected": bool(r.is_selected),
        }
        for r in snapshot.workflow_rows[:MAX_WORKFLOWS_ROWS]
    ]
    step_rows: list[dict[str, Any]] = [
        {
            "step_id": _sanitize_id(r.step_id, fallback=f"step_{idx}"),
            "index": min(max(0, int(r.index)), MAX_WORKFLOWS_COUNT),
            "step_type": _sanitize_single_line(r.step_type, max_bytes=64),
            "type_label": _sanitize_single_line(r.type_label, max_bytes=128),
            "name": _sanitize_single_line(r.name),
            "summary": _sanitize_single_line(r.summary),
            "retry": min(max(0, int(r.retry)), MAX_WORKFLOWS_COUNT),
            "timeout_seconds": min(max(0, int(r.timeout_seconds)), MAX_WORKFLOWS_COUNT),
            "issue_count": min(max(0, int(r.issue_count)), MAX_WORKFLOWS_COUNT),
        }
        for idx, r in enumerate(snapshot.step_rows[:MAX_WORKFLOWS_STEPS])
    ]
    rev_rows: list[dict[str, Any]] = [
        {
            "revision_id": _sanitize_id(r.revision_id, fallback=f"rev_{idx}"),
            "parent_count": min(max(0, int(r.parent_count)), MAX_WORKFLOWS_COUNT),
            "is_head": bool(r.is_head),
            "is_inspected": bool(r.is_inspected),
            "step_count": min(max(0, int(r.step_count)), MAX_WORKFLOWS_COUNT),
            "name": _sanitize_single_line(r.name),
        }
        for idx, r in enumerate(snapshot.revision_rows[:MAX_WORKFLOWS_REVISIONS])
    ]
    issues = [
        {
            "pointer": _sanitize_single_line(i.pointer, max_bytes=MAX_WORKFLOWS_POINTER_CHARS),
            "code": _sanitize_single_line(i.code, max_bytes=64),
            "message": _sanitize_single_line(i.message),
        }
        for i in snapshot.issues[:MAX_WORKFLOWS_ISSUES]
    ]

    wf_id_set = {r["workflow_id"] for r in wf_rows}
    step_id_set = {r["step_id"] for r in step_rows}
    rev_id_set = {r["revision_id"] for r in rev_rows}

    sel_wf = _sanitize_id(snapshot.selected_workflow_id)
    if sel_wf and sel_wf not in wf_id_set:
        sel_wf = wf_rows[0]["workflow_id"] if wf_rows else ""
    for row in wf_rows:
        row["is_selected"] = bool(sel_wf) and row["workflow_id"] == sel_wf

    sel_step = _sanitize_id(snapshot.selected_step_id)
    if sel_step and sel_step not in step_id_set:
        sel_step = step_rows[0]["step_id"] if step_rows else ""

    sel_rev = _sanitize_id(snapshot.selected_revision_id)
    if sel_rev and sel_rev not in rev_id_set:
        sel_rev = rev_rows[0]["revision_id"] if rev_rows else ""

    wf_detail_payload: dict[str, Any] | None = None
    if snapshot.selected_workflow_detail is not None and sel_wf:
        d = snapshot.selected_workflow_detail
        detail_wf_id = _sanitize_id(d.workflow_id)
        if detail_wf_id == sel_wf:
            wf_detail_payload = {
                "workflow_id": detail_wf_id,
                "head_revision_id": _sanitize_id(d.head_revision_id),
                "name": _sanitize_single_line(d.name),
                "description": _sanitize_multiline(d.description),
                "step_count": min(max(len(step_rows), int(d.step_count)), MAX_WORKFLOWS_COUNT),
                "input_keys": [
                    _sanitize_single_line(k, max_bytes=128)
                    for k in d.input_keys[:MAX_WORKFLOWS_INPUT_KEYS]
                ],
                "is_dirty": bool(d.is_dirty),
                "is_inspecting": bool(d.is_inspecting),
                "inspected_revision_id": _sanitize_id(d.inspected_revision_id),
                "draft_error": _sanitize_single_line(d.draft_error),
                "raw_json_excerpt": _sanitize_multiline(d.raw_json_excerpt),
                "run_readiness_ok": bool(d.run_readiness_ok),
                "run_readiness_reason": _sanitize_single_line(d.run_readiness_reason),
                "can_save": bool(d.can_save),
                "can_discard": bool(d.can_discard),
                "can_edit_steps": bool(d.can_edit_steps),
            }

    step_detail_payload: dict[str, Any] | None = None
    if snapshot.selected_step_detail is not None and sel_step:
        sd = snapshot.selected_step_detail
        detail_sid = _sanitize_id(sd.step_id)
        if detail_sid == sel_step:
            step_detail_payload = {
                "step_id": detail_sid,
                "index": min(max(0, int(sd.index)), MAX_WORKFLOWS_COUNT),
                "step_type": _sanitize_single_line(sd.step_type, max_bytes=64),
                "type_label": _sanitize_single_line(sd.type_label, max_bytes=128),
                "name": _sanitize_single_line(sd.name),
                "retry": min(max(0, int(sd.retry)), MAX_WORKFLOWS_COUNT),
                "timeout_seconds": min(max(0, int(sd.timeout_seconds)), MAX_WORKFLOWS_COUNT),
                "fields": [
                    {
                        "pointer": _sanitize_single_line(
                            f.pointer, max_bytes=MAX_WORKFLOWS_POINTER_CHARS
                        ),
                        "label": _sanitize_single_line(f.label, max_bytes=128),
                        "value_text": _sanitize_multiline(
                            f.value_text, max_bytes=MAX_WORKFLOWS_BODY_BYTES
                        ),
                        "value_type": (
                            f.value_type
                            if f.value_type in WORKFLOWS_FIELD_VALUE_TYPES
                            else "string"
                        ),
                        "required": bool(f.required),
                        "multiline": bool(f.multiline),
                        "editable": bool(f.editable),
                    }
                    for f in sd.fields[:MAX_WORKFLOWS_FIELDS]
                ],
                "raw_json_excerpt": _sanitize_multiline(sd.raw_json_excerpt),
                "can_move_up": bool(sd.can_move_up),
                "can_move_down": bool(sd.can_move_down),
                "can_duplicate": bool(sd.can_duplicate),
                "can_delete": bool(sd.can_delete),
            }

    run_payload: dict[str, Any] | None = None
    if snapshot.run_view is not None:
        rv = snapshot.run_view
        run_payload = {
            "run_id": _sanitize_id(rv.run_id),
            "workflow_id": _sanitize_id(rv.workflow_id),
            "revision_id": _sanitize_id(rv.revision_id),
            "step_id": _sanitize_id(rv.step_id),
            "state": _sanitize_single_line(rv.state, max_bytes=64),
            "message_code": _sanitize_single_line(rv.message_code, max_bytes=128),
            "review_instructions": _sanitize_multiline(rv.review_instructions),
            "review_text": _sanitize_multiline(rv.review_text),
            "note_id": _sanitize_id(rv.note_id),
            "pending_effect_summary": _sanitize_single_line(rv.pending_effect_summary),
            "pending_effect_digest": _sanitize_id(rv.pending_effect_digest),
            "can_cancel": bool(rv.can_cancel),
            "can_answer_review": bool(rv.can_answer_review),
            "can_answer_effect": bool(rv.can_answer_effect),
        }

    total_wf = min(
        max(len(wf_rows), int(snapshot.total_workflows_count)), MAX_WORKFLOWS_COUNT
    )
    total_steps = min(max(len(step_rows), int(snapshot.step_count)), MAX_WORKFLOWS_COUNT)
    total_revs = min(
        max(len(rev_rows), int(snapshot.revision_count)), MAX_WORKFLOWS_COUNT
    )
    total_issues = min(max(len(issues), int(snapshot.issue_count)), MAX_WORKFLOWS_COUNT)

    payload: dict[str, Any] = {
        "schema_version": WORKFLOWS_PROTOCOL_SCHEMA_VERSION,
        "revision": max(0, int(snapshot.revision)),
        "view": snapshot.view if snapshot.view in WORKFLOWS_VIEW_MODES else "library",
        "filter_text": _sanitize_query(snapshot.filter_text),
        "status_line": _sanitize_single_line(snapshot.status_line),
        "draft_status": (
            snapshot.draft_status
            if snapshot.draft_status in WORKFLOWS_DRAFT_STATUSES
            else "clean"
        ),
        "total_workflows_count": total_wf,
        "issue_count": total_issues,
        "step_count": total_steps,
        "revision_count": total_revs,
        "selected_workflow_id": sel_wf,
        "selected_step_id": sel_step,
        "selected_revision_id": sel_rev,
        "workflow_rows": wf_rows,
        "step_rows": step_rows,
        "revision_rows": rev_rows,
        "issues": issues,
        "capabilities": {
            "authoring_available": bool(snapshot.capabilities.authoring_available),
            "session_available": bool(snapshot.capabilities.session_available),
            "can_create": bool(snapshot.capabilities.can_create),
            "can_save": bool(snapshot.capabilities.can_save),
            "can_edit": bool(snapshot.capabilities.can_edit),
            "can_run_control": bool(snapshot.capabilities.can_run_control),
            "authorable_step_types": [
                st
                for st in snapshot.capabilities.authorable_step_types
                if st in AUTHORABLE_STEP_TYPES
            ],
        },
    }
    if wf_detail_payload is not None:
        payload["selected_workflow_detail"] = wf_detail_payload
    if step_detail_payload is not None:
        payload["selected_step_detail"] = step_detail_payload
    if run_payload is not None:
        payload["run_view"] = run_payload
    return payload


def _parse_snapshot_payload(raw_payload: Any) -> WorkflowsViewSnapshot:
    data = _require_exact_keys(
        raw_payload,
        frozenset(
            {
                "schema_version",
                "revision",
                "view",
                "filter_text",
                "status_line",
                "draft_status",
                "total_workflows_count",
                "issue_count",
                "step_count",
                "revision_count",
                "selected_workflow_id",
                "selected_step_id",
                "selected_revision_id",
                "workflow_rows",
                "step_rows",
                "revision_rows",
                "issues",
                "capabilities",
            }
        ),
        frozenset(
            {
                "selected_workflow_detail",
                "selected_step_detail",
                "run_view",
            }
        ),
    )

    schema_version = _validate_int(data["schema_version"], min_value=0, max_value=_U32_MAX)
    if schema_version != WORKFLOWS_PROTOCOL_SCHEMA_VERSION:
        raise ControlProtocolError("unsupported_schema_version")

    revision = _validate_int(data["revision"])
    view = _validate_enum(
        data["view"], WORKFLOWS_VIEW_MODES, err_code="invalid_workflows_view"
    )
    filter_text = _validate_query(data["filter_text"])
    status_line = _validate_text(data["status_line"])
    draft_status = _validate_enum(data["draft_status"], WORKFLOWS_DRAFT_STATUSES)
    total_workflows_count = _validate_int(
        data["total_workflows_count"], max_value=MAX_WORKFLOWS_COUNT
    )
    issue_count = _validate_int(data["issue_count"], max_value=MAX_WORKFLOWS_COUNT)
    step_count = _validate_int(data["step_count"], max_value=MAX_WORKFLOWS_COUNT)
    revision_count = _validate_int(data["revision_count"], max_value=MAX_WORKFLOWS_COUNT)
    selected_workflow_id = _validate_id(data["selected_workflow_id"], allow_empty=True)
    selected_step_id = _validate_id(data["selected_step_id"], allow_empty=True)
    selected_revision_id = _validate_id(data["selected_revision_id"], allow_empty=True)

    raw_wf_rows = data["workflow_rows"]
    if not isinstance(raw_wf_rows, list) or len(raw_wf_rows) > MAX_WORKFLOWS_ROWS:
        raise ControlProtocolError("invalid_payload_field")
    wf_rows: list[WorkflowSummaryRowView] = []
    for item in raw_wf_rows:
        r = _require_exact_keys(
            item,
            frozenset(
                {
                    "workflow_id",
                    "head_revision_id",
                    "name",
                    "step_count",
                    "is_dirty",
                    "is_selected",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        wf_rows.append(
            WorkflowSummaryRowView(
                workflow_id=_validate_id(r["workflow_id"]),
                head_revision_id=_validate_id(r["head_revision_id"], allow_empty=True),
                name=_validate_text(r["name"]),
                step_count=_validate_int(r["step_count"], max_value=MAX_WORKFLOWS_COUNT),
                is_dirty=_validate_bool(r["is_dirty"]),
                is_selected=_validate_bool(r["is_selected"]),
            )
        )

    raw_step_rows = data["step_rows"]
    if not isinstance(raw_step_rows, list) or len(raw_step_rows) > MAX_WORKFLOWS_STEPS:
        raise ControlProtocolError("invalid_payload_field")
    step_rows: list[WorkflowStepRowView] = []
    for item in raw_step_rows:
        r = _require_exact_keys(
            item,
            frozenset(
                {
                    "step_id",
                    "index",
                    "step_type",
                    "type_label",
                    "name",
                    "summary",
                    "retry",
                    "timeout_seconds",
                    "issue_count",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        step_rows.append(
            WorkflowStepRowView(
                step_id=_validate_id(r["step_id"]),
                index=_validate_int(r["index"], max_value=MAX_WORKFLOWS_COUNT),
                step_type=_validate_text(r["step_type"], max_bytes=64),
                type_label=_validate_text(r["type_label"], max_bytes=128),
                name=_validate_text(r["name"]),
                summary=_validate_text(r["summary"]),
                retry=_validate_int(r["retry"], max_value=MAX_WORKFLOWS_COUNT),
                timeout_seconds=_validate_int(
                    r["timeout_seconds"], max_value=MAX_WORKFLOWS_COUNT
                ),
                issue_count=_validate_int(r["issue_count"], max_value=MAX_WORKFLOWS_COUNT),
            )
        )

    raw_rev_rows = data["revision_rows"]
    if not isinstance(raw_rev_rows, list) or len(raw_rev_rows) > MAX_WORKFLOWS_REVISIONS:
        raise ControlProtocolError("invalid_payload_field")
    rev_rows: list[WorkflowRevisionRowView] = []
    for item in raw_rev_rows:
        r = _require_exact_keys(
            item,
            frozenset(
                {
                    "revision_id",
                    "parent_count",
                    "is_head",
                    "is_inspected",
                    "step_count",
                    "name",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        rev_rows.append(
            WorkflowRevisionRowView(
                revision_id=_validate_id(r["revision_id"]),
                parent_count=_validate_int(r["parent_count"], max_value=MAX_WORKFLOWS_COUNT),
                is_head=_validate_bool(r["is_head"]),
                is_inspected=_validate_bool(r["is_inspected"]),
                step_count=_validate_int(r["step_count"], max_value=MAX_WORKFLOWS_COUNT),
                name=_validate_text(r["name"]),
            )
        )

    raw_issues = data["issues"]
    if not isinstance(raw_issues, list) or len(raw_issues) > MAX_WORKFLOWS_ISSUES:
        raise ControlProtocolError("invalid_payload_field")
    issues: list[WorkflowIssueView] = []
    for item in raw_issues:
        r = _require_exact_keys(
            item,
            frozenset({"pointer", "code", "message"}),
            non_object_code="invalid_payload_field",
        )
        issues.append(
            WorkflowIssueView(
                pointer=_validate_text(r["pointer"], max_bytes=MAX_WORKFLOWS_POINTER_CHARS),
                code=_validate_text(r["code"], max_bytes=64),
                message=_validate_text(r["message"]),
            )
        )

    # Cross-field snapshot invariants.
    if (
        total_workflows_count < len(wf_rows)
        or step_count < len(step_rows)
        or revision_count < len(rev_rows)
        or issue_count < len(issues)
    ):
        raise ControlProtocolError("invalid_payload_field")

    if selected_workflow_id and not any(
        r.workflow_id == selected_workflow_id for r in wf_rows
    ):
        raise ControlProtocolError("invalid_payload_field")
    if selected_step_id and not any(r.step_id == selected_step_id for r in step_rows):
        raise ControlProtocolError("invalid_payload_field")
    if selected_revision_id and not any(
        r.revision_id == selected_revision_id for r in rev_rows
    ):
        raise ControlProtocolError("invalid_payload_field")

    wf_detail: WorkflowDetailView | None = None
    if "selected_workflow_detail" in data:
        d = _require_exact_keys(
            data["selected_workflow_detail"],
            frozenset(
                {
                    "workflow_id",
                    "head_revision_id",
                    "name",
                    "description",
                    "step_count",
                    "input_keys",
                    "is_dirty",
                    "is_inspecting",
                    "inspected_revision_id",
                    "draft_error",
                    "raw_json_excerpt",
                    "run_readiness_ok",
                    "run_readiness_reason",
                    "can_save",
                    "can_discard",
                    "can_edit_steps",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        raw_ikeys = d["input_keys"]
        if not isinstance(raw_ikeys, list) or len(raw_ikeys) > MAX_WORKFLOWS_INPUT_KEYS:
            raise ControlProtocolError("invalid_payload_field")
        detail_wf_id = _validate_id(d["workflow_id"])
        if detail_wf_id != selected_workflow_id:
            raise ControlProtocolError("invalid_payload_field")
        wf_detail = WorkflowDetailView(
            workflow_id=detail_wf_id,
            head_revision_id=_validate_id(d["head_revision_id"], allow_empty=True),
            name=_validate_text(d["name"]),
            description=_validate_text(
                d["description"], max_bytes=MAX_WORKFLOWS_BODY_BYTES, allow_multiline=True
            ),
            step_count=_validate_int(d["step_count"], max_value=MAX_WORKFLOWS_COUNT),
            input_keys=tuple(_validate_text(k, max_bytes=128) for k in raw_ikeys),
            is_dirty=_validate_bool(d["is_dirty"]),
            is_inspecting=_validate_bool(d["is_inspecting"]),
            inspected_revision_id=_validate_id(
                d["inspected_revision_id"], allow_empty=True
            ),
            draft_error=_validate_text(d["draft_error"]),
            raw_json_excerpt=_validate_text(
                d["raw_json_excerpt"],
                max_bytes=MAX_WORKFLOWS_BODY_BYTES,
                allow_multiline=True,
            ),
            run_readiness_ok=_validate_bool(d["run_readiness_ok"]),
            run_readiness_reason=_validate_text(d["run_readiness_reason"]),
            can_save=_validate_bool(d["can_save"]),
            can_discard=_validate_bool(d["can_discard"]),
            can_edit_steps=_validate_bool(d["can_edit_steps"]),
        )

    step_detail: WorkflowStepDetailView | None = None
    if "selected_step_detail" in data:
        sd = _require_exact_keys(
            data["selected_step_detail"],
            frozenset(
                {
                    "step_id",
                    "index",
                    "step_type",
                    "type_label",
                    "name",
                    "retry",
                    "timeout_seconds",
                    "fields",
                    "raw_json_excerpt",
                    "can_move_up",
                    "can_move_down",
                    "can_duplicate",
                    "can_delete",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        detail_sid = _validate_id(sd["step_id"])
        if detail_sid != selected_step_id:
            raise ControlProtocolError("invalid_payload_field")
        raw_fields = sd["fields"]
        if not isinstance(raw_fields, list) or len(raw_fields) > MAX_WORKFLOWS_FIELDS:
            raise ControlProtocolError("invalid_payload_field")
        field_views: list[WorkflowStepFieldView] = []
        for fitem in raw_fields:
            f = _require_exact_keys(
                fitem,
                frozenset(
                    {
                        "pointer",
                        "label",
                        "value_text",
                        "value_type",
                        "required",
                        "multiline",
                        "editable",
                    }
                ),
                non_object_code="invalid_payload_field",
            )
            field_views.append(
                WorkflowStepFieldView(
                    pointer=_validate_text(
                        f["pointer"], max_bytes=MAX_WORKFLOWS_POINTER_CHARS
                    ),
                    label=_validate_text(f["label"], max_bytes=128),
                    value_text=_validate_text(
                        f["value_text"],
                        max_bytes=MAX_WORKFLOWS_BODY_BYTES,
                        allow_multiline=True,
                    ),
                    value_type=_validate_enum(
                        f["value_type"], WORKFLOWS_FIELD_VALUE_TYPES
                    ),
                    required=_validate_bool(f["required"]),
                    multiline=_validate_bool(f["multiline"]),
                    editable=_validate_bool(f["editable"]),
                )
            )
        step_detail = WorkflowStepDetailView(
            step_id=detail_sid,
            index=_validate_int(sd["index"], max_value=MAX_WORKFLOWS_COUNT),
            step_type=_validate_text(sd["step_type"], max_bytes=64),
            type_label=_validate_text(sd["type_label"], max_bytes=128),
            name=_validate_text(sd["name"]),
            retry=_validate_int(sd["retry"], max_value=MAX_WORKFLOWS_COUNT),
            timeout_seconds=_validate_int(
                sd["timeout_seconds"], max_value=MAX_WORKFLOWS_COUNT
            ),
            fields=tuple(field_views),
            raw_json_excerpt=_validate_text(
                sd["raw_json_excerpt"],
                max_bytes=MAX_WORKFLOWS_BODY_BYTES,
                allow_multiline=True,
            ),
            can_move_up=_validate_bool(sd["can_move_up"]),
            can_move_down=_validate_bool(sd["can_move_down"]),
            can_duplicate=_validate_bool(sd["can_duplicate"]),
            can_delete=_validate_bool(sd["can_delete"]),
        )

    run_view: WorkflowRunView | None = None
    if "run_view" in data:
        rv = _require_exact_keys(
            data["run_view"],
            frozenset(
                {
                    "run_id",
                    "workflow_id",
                    "revision_id",
                    "step_id",
                    "state",
                    "message_code",
                    "review_instructions",
                    "review_text",
                    "note_id",
                    "pending_effect_summary",
                    "pending_effect_digest",
                    "can_cancel",
                    "can_answer_review",
                    "can_answer_effect",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        run_view = WorkflowRunView(
            run_id=_validate_id(rv["run_id"], allow_empty=True),
            workflow_id=_validate_id(rv["workflow_id"], allow_empty=True),
            revision_id=_validate_id(rv["revision_id"], allow_empty=True),
            step_id=_validate_id(rv["step_id"], allow_empty=True),
            state=_validate_text(rv["state"], max_bytes=64),
            message_code=_validate_text(rv["message_code"], max_bytes=128),
            review_instructions=_validate_text(
                rv["review_instructions"],
                max_bytes=MAX_WORKFLOWS_BODY_BYTES,
                allow_multiline=True,
            ),
            review_text=_validate_text(
                rv["review_text"],
                max_bytes=MAX_WORKFLOWS_BODY_BYTES,
                allow_multiline=True,
            ),
            note_id=_validate_id(rv["note_id"], allow_empty=True),
            pending_effect_summary=_validate_text(rv["pending_effect_summary"]),
            pending_effect_digest=_validate_id(
                rv["pending_effect_digest"], allow_empty=True
            ),
            can_cancel=_validate_bool(rv["can_cancel"]),
            can_answer_review=_validate_bool(rv["can_answer_review"]),
            can_answer_effect=_validate_bool(rv["can_answer_effect"]),
        )

    caps_raw = _require_exact_keys(
        data["capabilities"],
        frozenset(
            {
                "authoring_available",
                "session_available",
                "can_create",
                "can_save",
                "can_edit",
                "can_run_control",
                "authorable_step_types",
            }
        ),
        non_object_code="invalid_payload_field",
    )
    raw_stypes = caps_raw["authorable_step_types"]
    if not isinstance(raw_stypes, list) or len(raw_stypes) > 32:
        raise ControlProtocolError("invalid_payload_field")
    stypes = tuple(_validate_enum(st, AUTHORABLE_STEP_TYPES) for st in raw_stypes)
    caps = WorkflowsCapabilitiesView(
        authoring_available=_validate_bool(caps_raw["authoring_available"]),
        session_available=_validate_bool(caps_raw["session_available"]),
        can_create=_validate_bool(caps_raw["can_create"]),
        can_save=_validate_bool(caps_raw["can_save"]),
        can_edit=_validate_bool(caps_raw["can_edit"]),
        can_run_control=_validate_bool(caps_raw["can_run_control"]),
        authorable_step_types=stypes,
    )

    return WorkflowsViewSnapshot(
        revision=revision,
        view=view,  # type: ignore[arg-type]
        filter_text=filter_text,
        status_line=status_line,
        draft_status=draft_status,
        total_workflows_count=total_workflows_count,
        issue_count=issue_count,
        step_count=step_count,
        revision_count=revision_count,
        selected_workflow_id=selected_workflow_id,
        selected_step_id=selected_step_id,
        selected_revision_id=selected_revision_id,
        workflow_rows=tuple(wf_rows),
        step_rows=tuple(step_rows),
        revision_rows=tuple(rev_rows),
        issues=tuple(issues),
        selected_workflow_detail=wf_detail,
        selected_step_detail=step_detail,
        run_view=run_view,
        capabilities=caps,
    )


# -- Protocol Message Dataclasses --------------------------------------------


@dataclass(frozen=True)
class WorkflowsSnapshotRequest:
    refresh: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {"refresh": bool(self.refresh)}

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "workflows.snapshot.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WorkflowsSnapshotRequest:
        payload = _validate_envelope(message, "workflows.snapshot.request")
        data = _require_exact_keys(payload, frozenset(), frozenset({"refresh"}))
        refresh = _validate_bool(data["refresh"]) if "refresh" in data else False
        return cls(refresh=refresh)


@dataclass(frozen=True)
class WorkflowsSnapshotResponse:
    snapshot: WorkflowsViewSnapshot

    @property
    def revision(self) -> int:
        return self.snapshot.revision

    def to_payload(self) -> dict[str, Any]:
        return _serialize_snapshot_payload(self.snapshot)

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "workflows.snapshot.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WorkflowsSnapshotResponse:
        payload = _validate_envelope(message, "workflows.snapshot.response")
        return cls(snapshot=_parse_snapshot_payload(payload))


@dataclass(frozen=True)
class WorkflowsCommandRequest:
    action: str
    view: str | None = None
    filter_text: str | None = None
    workflow_id: str | None = None
    step_id: str | None = None
    after_step_id: str | None = None
    step_type: str | None = None
    direction: str | None = None
    name: str | None = None
    pointer: str | None = None
    value_text: str | None = None
    as_json: bool | None = None
    revision_id: str | None = None
    run_id: str | None = None
    accept: bool | None = None
    review_text: str | None = None
    effect_digest: str | None = None
    approved: bool | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": self.action}
        for key in (
            "view",
            "filter_text",
            "workflow_id",
            "step_id",
            "after_step_id",
            "step_type",
            "direction",
            "name",
            "pointer",
            "value_text",
            "as_json",
            "revision_id",
            "run_id",
            "accept",
            "review_text",
            "effect_digest",
            "approved",
        ):
            val = getattr(self, key)
            if val is not None:
                payload[key] = val
        return payload

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "workflows.command.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WorkflowsCommandRequest:
        payload = _validate_envelope(message, "workflows.command.request")
        if "action" not in payload:
            raise ControlProtocolError("missing_payload_field")
        action = _validate_enum(
            payload["action"], WORKFLOWS_ACTIONS, err_code="invalid_workflows_action"
        )
        if action in (
            "refresh",
            "clear_filters",
            "save_revision",
            "discard_draft",
            "validate_draft",
            "return_to_draft",
            "copy_inspected_to_head",
        ):
            _require_exact_keys(payload, frozenset({"action"}))
            return cls(action=action)
        if action == "set_view":
            data = _require_exact_keys(payload, frozenset({"action", "view"}))
            return cls(
                action=action,
                view=_validate_enum(
                    data["view"],
                    WORKFLOWS_VIEW_MODES,
                    err_code="invalid_workflows_view",
                ),
            )
        if action == "set_filter":
            data = _require_exact_keys(payload, frozenset({"action", "filter_text"}))
            return cls(action=action, filter_text=_validate_query(data["filter_text"]))
        if action == "select_workflow":
            data = _require_exact_keys(payload, frozenset({"action", "workflow_id"}))
            return cls(action=action, workflow_id=_validate_id(data["workflow_id"]))
        if action in ("select_step", "duplicate_step", "delete_step"):
            data = _require_exact_keys(payload, frozenset({"action", "step_id"}))
            return cls(action=action, step_id=_validate_id(data["step_id"]))
        if action == "move_selection":
            data = _require_exact_keys(payload, frozenset({"action", "direction"}))
            return cls(
                action=action,
                direction=_validate_enum(data["direction"], WORKFLOWS_DIRECTIONS),
            )
        if action == "apply_nav_context":
            data = _require_exact_keys(
                payload, frozenset({"action"}), frozenset({"workflow_id", "view"})
            )
            if "workflow_id" not in data and "view" not in data:
                raise ControlProtocolError("missing_payload_field")
            wf_id = (
                _validate_id(data["workflow_id"]) if "workflow_id" in data else None
            )
            view = (
                _validate_enum(
                    data["view"],
                    WORKFLOWS_VIEW_MODES,
                    err_code="invalid_workflows_view",
                )
                if "view" in data
                else None
            )
            return cls(action=action, workflow_id=wf_id, view=view)
        if action == "create_workflow":
            data = _require_exact_keys(payload, frozenset({"action", "name"}))
            name = _validate_text(data["name"], max_bytes=MAX_WORKFLOWS_NAME_CHARS * 4)
            if not name.strip() or len(name) > MAX_WORKFLOWS_NAME_CHARS:
                raise ControlProtocolError("invalid_payload_field")
            return cls(action=action, name=name)
        if action == "add_step":
            data = _require_exact_keys(
                payload, frozenset({"action", "step_type"}), frozenset({"after_step_id"})
            )
            step_type = _validate_enum(
                data["step_type"],
                AUTHORABLE_STEP_TYPES,
                err_code="invalid_payload_field",
            )
            after_id = (
                _validate_id(data["after_step_id"], allow_empty=True)
                if "after_step_id" in data
                else None
            )
            return cls(action=action, step_type=step_type, after_step_id=after_id)
        if action == "move_step":
            data = _require_exact_keys(
                payload, frozenset({"action", "step_id", "direction"})
            )
            return cls(
                action=action,
                step_id=_validate_id(data["step_id"]),
                direction=_validate_enum(data["direction"], WORKFLOWS_DIRECTIONS),
            )
        if action == "edit_field":
            data = _require_exact_keys(
                payload,
                frozenset({"action", "pointer", "value_text"}),
                frozenset({"as_json"}),
            )
            return cls(
                action=action,
                pointer=_validate_pointer(data["pointer"]),
                value_text=_validate_text(
                    data["value_text"],
                    max_bytes=MAX_WORKFLOWS_BODY_BYTES,
                    allow_multiline=True,
                ),
                as_json=(
                    _validate_bool(data["as_json"]) if "as_json" in data else None
                ),
            )
        if action == "inspect_revision":
            data = _require_exact_keys(payload, frozenset({"action", "revision_id"}))
            return cls(action=action, revision_id=_validate_id(data["revision_id"]))
        if action == "cancel_run":
            data = _require_exact_keys(payload, frozenset({"action", "run_id"}))
            return cls(action=action, run_id=_validate_id(data["run_id"]))
        if action == "answer_review":
            data = _require_exact_keys(
                payload,
                frozenset({"action", "run_id", "step_id", "accept"}),
                frozenset({"review_text"}),
            )
            review_text = (
                _validate_text(
                    data["review_text"],
                    max_bytes=MAX_WORKFLOWS_BODY_BYTES,
                    allow_multiline=True,
                )
                if "review_text" in data
                else None
            )
            return cls(
                action=action,
                run_id=_validate_id(data["run_id"]),
                step_id=_validate_id(data["step_id"]),
                accept=_validate_bool(data["accept"]),
                review_text=review_text,
            )
        if action == "answer_effect":
            data = _require_exact_keys(
                payload,
                frozenset(
                    {"action", "run_id", "step_id", "effect_digest", "approved"}
                ),
            )
            return cls(
                action=action,
                run_id=_validate_id(data["run_id"]),
                step_id=_validate_id(data["step_id"]),
                effect_digest=_validate_id(data["effect_digest"]),
                approved=_validate_bool(data["approved"]),
            )
        raise ControlProtocolError("invalid_workflows_action")


@dataclass(frozen=True)
class WorkflowsCommandResponse:
    action: str
    accepted: bool
    revision: int
    status: str
    message: str
    severity: str = "information"
    snapshot: WorkflowsViewSnapshot | None = None
    reason: str | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": self.action,
            "accepted": bool(self.accepted),
            "revision": max(0, int(self.revision)),
            "status": self.status if self.status in WORKFLOWS_STATUSES else "error",
            "message": _sanitize_single_line(self.message),
            "severity": (
                self.severity if self.severity in WORKFLOWS_SEVERITIES else "information"
            ),
        }
        if self.snapshot is not None:
            payload["snapshot"] = _serialize_snapshot_payload(self.snapshot)
        if self.reason is not None:
            payload["reason"] = _sanitize_single_line(self.reason, max_bytes=128)
        return payload

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "workflows.command.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WorkflowsCommandResponse:
        payload = _validate_envelope(message, "workflows.command.response")
        data = _require_exact_keys(
            payload,
            frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
            frozenset({"snapshot", "reason"}),
        )
        action = _validate_enum(
            data["action"], WORKFLOWS_ACTIONS, err_code="invalid_workflows_action"
        )
        accepted = _validate_bool(data["accepted"])
        revision = _validate_int(data["revision"])
        status = _validate_enum(data["status"], WORKFLOWS_STATUSES)
        msg_text = _validate_text(data["message"])
        severity = _validate_enum(data["severity"], WORKFLOWS_SEVERITIES)
        if "snapshot" in data:
            if not isinstance(data["snapshot"], Mapping):
                raise ControlProtocolError("invalid_payload_field")
            snap: WorkflowsViewSnapshot | None = _parse_snapshot_payload(data["snapshot"])
        else:
            snap = None
        reason = (
            _validate_text(data["reason"], max_bytes=128)
            if "reason" in data
            else None
        )
        return cls(
            action=action,
            accepted=accepted,
            revision=revision,
            status=status,
            message=msg_text,
            severity=severity,
            snapshot=snap,
            reason=reason,
        )


@dataclass(frozen=True)
class WorkflowsChangedEvent:
    revision: int
    view: str
    total_workflows_count: int
    issue_count: int
    draft_status: str
    run_state: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "revision": max(0, int(self.revision)),
            "view": self.view if self.view in WORKFLOWS_VIEW_MODES else "library",
            "total_workflows_count": min(
                max(0, int(self.total_workflows_count)), MAX_WORKFLOWS_COUNT
            ),
            "issue_count": min(max(0, int(self.issue_count)), MAX_WORKFLOWS_COUNT),
            "draft_status": (
                self.draft_status
                if self.draft_status in WORKFLOWS_DRAFT_STATUSES
                else "clean"
            ),
            "run_state": _sanitize_single_line(self.run_state, max_bytes=64),
        }

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "workflows.changed",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WorkflowsChangedEvent:
        payload = _validate_envelope(message, "workflows.changed")
        data = _require_exact_keys(
            payload,
            frozenset(
                {
                    "revision",
                    "view",
                    "total_workflows_count",
                    "issue_count",
                    "draft_status",
                    "run_state",
                }
            ),
        )
        return cls(
            revision=_validate_int(data["revision"]),
            view=_validate_enum(
                data["view"], WORKFLOWS_VIEW_MODES, err_code="invalid_workflows_view"
            ),
            total_workflows_count=_validate_int(
                data["total_workflows_count"], max_value=MAX_WORKFLOWS_COUNT
            ),
            issue_count=_validate_int(
                data["issue_count"], max_value=MAX_WORKFLOWS_COUNT
            ),
            draft_status=_validate_enum(
                data["draft_status"], WORKFLOWS_DRAFT_STATUSES
            ),
            run_state=_validate_text(data["run_state"], max_bytes=64),
        )


# -- Host Protocol Handler ---------------------------------------------------


class WorkflowsProtocolHostHandler:
    """Async control-channel dispatcher for ``workflows.*`` messages."""

    def __init__(self, service: WorkflowsViewService) -> None:
        self._service = service

    @property
    def service(self) -> WorkflowsViewService:
        return self._service

    @staticmethod
    def changed_event_from_snapshot(
        snapshot: WorkflowsViewSnapshot,
    ) -> dict[str, Any]:
        return WorkflowsChangedEvent(
            revision=snapshot.revision,
            view=snapshot.view,
            total_workflows_count=snapshot.total_workflows_count,
            issue_count=snapshot.issue_count,
            draft_status=snapshot.draft_status,
            run_state=snapshot.run_view.state if snapshot.run_view is not None else "idle",
        ).to_payload()

    async def handle_message(self, request: ControlMessage) -> ControlMessage:
        if request.message_type == "workflows.snapshot.request":
            req = WorkflowsSnapshotRequest.from_control_message(request)
            snap = await self._service.snapshot(refresh=req.refresh)
            return WorkflowsSnapshotResponse(snapshot=snap).to_control_message(
                request.request_id
            )
        if request.message_type == "workflows.command.request":
            cmd = WorkflowsCommandRequest.from_control_message(request)
            result = await self._dispatch_command(cmd)
            return WorkflowsCommandResponse(
                action=result.action,
                accepted=result.accepted,
                revision=result.revision,
                status=result.status,
                message=result.message,
                severity=result.severity,
                snapshot=result.snapshot,
                reason=result.reason,
            ).to_control_message(request.request_id)
        raise ControlProtocolError("authority_unavailable")

    async def _dispatch_command(
        self, cmd: WorkflowsCommandRequest
    ) -> WorkflowsCommandResult:
        action = cmd.action
        if action == "refresh":
            return await self._service.refresh()
        if action == "set_view":
            assert cmd.view is not None
            return await self._service.set_view(cmd.view)
        if action == "set_filter":
            assert cmd.filter_text is not None
            return await self._service.set_filter(cmd.filter_text)
        if action == "clear_filters":
            return await self._service.clear_filters()
        if action == "select_workflow":
            assert cmd.workflow_id is not None
            return await self._service.select_workflow(cmd.workflow_id)
        if action == "select_step":
            assert cmd.step_id is not None
            return await self._service.select_step(cmd.step_id)
        if action == "move_selection":
            assert cmd.direction is not None
            return await self._service.move_selection(cmd.direction)
        if action == "apply_nav_context":
            return await self._service.apply_nav_context(
                workflow_id=cmd.workflow_id, view=cmd.view
            )
        if action == "create_workflow":
            assert cmd.name is not None
            return await self._service.create_workflow(cmd.name)
        if action == "save_revision":
            return await self._service.save_revision()
        if action == "discard_draft":
            return await self._service.discard_draft()
        if action == "validate_draft":
            return await self._service.validate_draft()
        if action == "add_step":
            assert cmd.step_type is not None
            return await self._service.add_step(
                cmd.step_type, after_step_id=cmd.after_step_id
            )
        if action == "duplicate_step":
            assert cmd.step_id is not None
            return await self._service.duplicate_step(cmd.step_id)
        if action == "move_step":
            assert cmd.step_id is not None and cmd.direction is not None
            return await self._service.move_step(cmd.step_id, cmd.direction)
        if action == "delete_step":
            assert cmd.step_id is not None
            return await self._service.delete_step(cmd.step_id)
        if action == "edit_field":
            assert cmd.pointer is not None and cmd.value_text is not None
            return await self._service.edit_field(
                cmd.pointer, cmd.value_text, as_json=bool(cmd.as_json)
            )
        if action == "inspect_revision":
            assert cmd.revision_id is not None
            return await self._service.inspect_revision(cmd.revision_id)
        if action == "return_to_draft":
            return await self._service.return_to_draft()
        if action == "copy_inspected_to_head":
            return await self._service.copy_inspected_to_head()
        if action == "cancel_run":
            assert cmd.run_id is not None
            return await self._service.cancel_run(cmd.run_id)
        if action == "answer_review":
            assert (
                cmd.run_id is not None
                and cmd.step_id is not None
                and cmd.accept is not None
            )
            return await self._service.answer_review(
                cmd.run_id,
                cmd.step_id,
                accept=cmd.accept,
                review_text=cmd.review_text,
            )
        if action == "answer_effect":
            assert (
                cmd.run_id is not None
                and cmd.step_id is not None
                and cmd.effect_digest is not None
                and cmd.approved is not None
            )
            return await self._service.answer_effect(
                cmd.run_id,
                cmd.step_id,
                approved=cmd.approved,
                effect_digest=cmd.effect_digest,
            )
        raise ControlProtocolError("invalid_workflows_action")
