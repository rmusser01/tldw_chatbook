"""Typed protocol surface and fixture exporter for the ACP destination (ADR-385 Rule 5 Step 2).

Uses ``tldw_chatbook.Canvas.control_protocol`` v3 framing and envelopes directly
(ADR-385 Rule 4: zero second framing). Strictly Textual-free and app-free, with
typed Python decoders/validators mirroring ``shell-rs/src/acp_protocol.rs`` 1:1.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tldw_chatbook.ACP_Interop.acp_view_service import (
    DEFAULT_ACP_SESSION_TITLE,
    VALID_ACP_PROCESS_STATUSES,
    ACPCommandResult,
    ACPConsoleFollowIntent,
    ACPViewService,
    ACPViewSnapshot,
)
from tldw_chatbook.ACP_Interop.runtime_process import (
    ACPRuntimeProcessResult,
    ACPRuntimeProcessStatus,
)
from tldw_chatbook.ACP_Interop.runtime_session import ACPRuntimeSessionState
from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
    encode_control_frame,
)

#: Version of the ACP destination payload schema carried inside ControlMessage.
ACP_PROTOCOL_SCHEMA_VERSION = 1

#: Upper bound on ACP wire identifier lengths in Unicode scalar values.
MAX_ACP_ID_CHARS = 128

#: Upper bound on ACP follow target record ids (``local:acp_session:<session_id>``).
MAX_ACP_TARGET_ID_CHARS = 200

#: Upper bound on ACP launch/restart session title length in Unicode scalar values.
MAX_ACP_TITLE_CHARS = 128

#: Upper bound on ACP refusal reason length in Unicode scalar values.
MAX_ACP_REASON_CHARS = 128

#: Per-string UTF-8 byte ceiling for display strings in ACP snapshots/responses.
MAX_ACP_TEXT_BYTES = 4096

#: Deterministic positive epoch-ms deadline emitted in golden request fixtures.
FIXTURE_REQUEST_DEADLINE_MS = 1_900_000_005_000

#: Supported ACP command action names.
VALID_ACP_ACTIONS: frozenset[str] = frozenset(
    {
        "launch",
        "restart",
        "stop",
        "follow_in_console",
        "refresh",
    }
)

#: Supported severity values on command responses.
VALID_ACP_SEVERITIES: frozenset[str] = frozenset({"information", "warning", "error"})

#: Allowed payload keys per ACP command action (strict per-action schema parity with Rust).
_ALLOWED_COMMAND_KEYS: dict[str, frozenset[str]] = {
    "launch": frozenset({"action", "title"}),
    "restart": frozenset({"action", "title"}),
    "stop": frozenset({"action"}),
    "follow_in_console": frozenset({"action"}),
    "refresh": frozenset({"action"}),
}

_U64_MAX = (1 << 64) - 1
_U32_MAX = (1 << 32) - 1


def _has_control_chars(value: str) -> bool:
    """Reject C0 (< 0x20), DEL (0x7F), and C1 (0x80..=0x9F) control characters."""
    return any(
        ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F for ch in value
    )


def validate_acp_identifier(
    value: Any,
    *,
    allow_empty: bool = False,
    max_chars: int = MAX_ACP_ID_CHARS,
    err_code: str = "invalid_payload_field",
) -> str:
    """Validate a bounded, control-free ACP wire identifier."""
    if not isinstance(value, str):
        raise ControlProtocolError(err_code)
    if not value:
        if allow_empty:
            return value
        raise ControlProtocolError(err_code)
    if len(value) > max_chars or _has_control_chars(value):
        raise ControlProtocolError(err_code)
    return value


def _project_wire_id(
    raw_id: str,
    *,
    allow_empty: bool = True,
    max_chars: int = MAX_ACP_ID_CHARS,
) -> str:
    """Return ``raw_id`` unchanged when wire-safe, or a deterministic bounded hash id."""
    if not raw_id:
        return "" if allow_empty else "aid:empty"
    if len(raw_id) <= max_chars and not _has_control_chars(raw_id):
        return raw_id
    digest = hashlib.sha256(raw_id.encode("utf-8", errors="surrogatepass")).hexdigest()[
        :24
    ]
    return f"aid:{digest}"


def _validate_acp_title(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not (1 <= len(value.strip()) <= MAX_ACP_TITLE_CHARS)
        or len(value) > MAX_ACP_TITLE_CHARS
        or _has_control_chars(value)
    ):
        raise ControlProtocolError("invalid_acp_title")
    return value.strip()


def _validate_acp_reason(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not (1 <= len(value) <= MAX_ACP_REASON_CHARS)
        or _has_control_chars(value)
    ):
        raise ControlProtocolError("invalid_payload_field")
    return value


def _validate_bounded_str(value: Any, *, max_bytes: int = MAX_ACP_TEXT_BYTES) -> str:
    if not isinstance(value, str) or len(value.encode("utf-8")) > max_bytes:
        raise ControlProtocolError("invalid_payload_field")
    return value


def _truncate_utf8(value: str, *, max_bytes: int = MAX_ACP_TEXT_BYTES) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    ellipsis = "…"
    ellipsis_bytes = len(ellipsis.encode("utf-8"))
    budget = max(max_bytes - ellipsis_bytes, 0)
    cut = encoded[:budget].decode("utf-8", errors="ignore")
    return cut + ellipsis if budget > 0 else ""


def _validate_non_neg_int(value: Any, *, max_value: int = _U64_MAX) -> int:
    if type(value) is not int or value < 0 or value > max_value:
        raise ControlProtocolError("invalid_payload_field")
    return value


def _validate_bool(value: Any) -> bool:
    if type(value) is not bool:
        raise ControlProtocolError("invalid_payload_field")
    return value


def _validate_exact_keys(
    mapping: Any,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(mapping, Mapping):
        raise ControlProtocolError("invalid_payload_field")
    keys = frozenset(mapping)
    if required - keys:
        raise ControlProtocolError("missing_payload_field")
    if keys - required - optional:
        raise ControlProtocolError("unknown_payload_field")
    for opt in optional:
        if opt in mapping and mapping[opt] is None:
            raise ControlProtocolError("invalid_payload_field")
    return mapping


def _validate_process_status(value: Any) -> str:
    if not isinstance(value, str) or value not in VALID_ACP_PROCESS_STATUSES:
        raise ControlProtocolError("invalid_acp_status")
    return value


_SNAPSHOT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "revision",
        "runtime_configured",
        "has_session_payload",
        "process_status",
        "display_process_status",
        "title_state",
        "state_summary",
        "runtime_id",
        "runtime_display_name",
        "runtime_version",
        "session_id",
        "session_display_name",
        "session_status",
        "process_id",
        "started_at",
        "command_display",
        "launch_available",
        "stop_available",
        "process_recovery",
        "follow_label",
        "follow_disabled_reason",
        "launch_reason",
        "list_row_label",
        "list_row_badges",
        "session_detail_title",
        "runtime_line",
        "session_line",
    }
)

_FOLLOW_INTENT_KEYS: frozenset[str] = frozenset(
    {
        "destination",
        "target_id",
        "session_id",
        "runtime_id",
        "runtime_label",
        "title",
        "status",
    }
)


@dataclass(frozen=True, slots=True)
class ACPConsoleFollowIntentPayload:
    """Wire payload for following an active ACP session in Console."""

    destination: str
    target_id: str
    session_id: str
    runtime_id: str
    runtime_label: str
    title: str
    status: str

    def validate(self) -> None:
        dest = validate_acp_identifier(
            self.destination, err_code="invalid_acp_destination"
        )
        if dest != "chat":
            raise ControlProtocolError("invalid_acp_destination")
        validate_acp_identifier(
            self.target_id,
            max_chars=MAX_ACP_TARGET_ID_CHARS,
            err_code="invalid_acp_session_id",
        )
        validate_acp_identifier(self.session_id, err_code="invalid_acp_session_id")
        validate_acp_identifier(
            self.runtime_id, allow_empty=True, err_code="invalid_acp_runtime_id"
        )
        _validate_bounded_str(self.runtime_label)
        _validate_bounded_str(self.title)
        _validate_bounded_str(self.status)

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "destination": self.destination,
            "target_id": self.target_id,
            "session_id": self.session_id,
            "runtime_id": self.runtime_id,
            "runtime_label": self.runtime_label,
            "title": self.title,
            "status": self.status,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> ACPConsoleFollowIntentPayload:
        obj = _validate_exact_keys(payload, _FOLLOW_INTENT_KEYS)
        parsed = cls(
            destination=obj["destination"],
            target_id=obj["target_id"],
            session_id=obj["session_id"],
            runtime_id=obj["runtime_id"],
            runtime_label=obj["runtime_label"],
            title=obj["title"],
            status=obj["status"],
        )
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class ACPSnapshotRequest:
    refresh: bool | None = None

    def __post_init__(self) -> None:
        if self.refresh is not None and type(self.refresh) is not bool:
            raise ControlProtocolError("invalid_payload_field")

    def to_payload(self) -> dict[str, Any]:
        return {} if self.refresh is None else {"refresh": self.refresh}

    def to_control_message(
        self, request_id: str, deadline_ms: int | None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "acp.snapshot.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> ACPSnapshotRequest:
        if message.message_type != "acp.snapshot.request":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(message.payload, frozenset(), frozenset({"refresh"}))
        return cls(refresh=obj.get("refresh"))


@dataclass(frozen=True, slots=True)
class ACPSnapshotResponse:
    schema_version: int
    revision: int
    runtime_configured: bool
    has_session_payload: bool
    process_status: str
    display_process_status: str
    title_state: str
    state_summary: str
    runtime_id: str
    runtime_display_name: str
    runtime_version: str
    session_id: str
    session_display_name: str
    session_status: str
    process_id: int | None
    started_at: str | None
    command_display: str
    launch_available: bool
    stop_available: bool
    process_recovery: str
    follow_label: str
    follow_disabled_reason: str
    launch_reason: str
    list_row_label: str
    list_row_badges: str
    session_detail_title: str
    runtime_line: str
    session_line: str

    def validate(self) -> None:
        if type(self.schema_version) is not int or self.schema_version < 0:
            raise ControlProtocolError("invalid_payload_field")
        if self.schema_version != ACP_PROTOCOL_SCHEMA_VERSION:
            raise ControlProtocolError("unsupported_acp_schema_version")
        _validate_non_neg_int(self.revision)
        _validate_bool(self.runtime_configured)
        _validate_bool(self.has_session_payload)
        _validate_process_status(self.process_status)
        _validate_bounded_str(self.display_process_status)
        _validate_bounded_str(self.title_state)
        _validate_bounded_str(self.state_summary)
        validate_acp_identifier(
            self.runtime_id, allow_empty=True, err_code="invalid_acp_runtime_id"
        )
        _validate_bounded_str(self.runtime_display_name)
        _validate_bounded_str(self.runtime_version)
        validate_acp_identifier(
            self.session_id, allow_empty=True, err_code="invalid_acp_session_id"
        )
        _validate_bounded_str(self.session_display_name)
        _validate_bounded_str(self.session_status)
        if self.process_id is not None:
            _validate_non_neg_int(self.process_id, max_value=_U32_MAX)
        if self.started_at is not None:
            _validate_bounded_str(self.started_at)
        _validate_bounded_str(self.command_display)
        _validate_bool(self.launch_available)
        _validate_bool(self.stop_available)
        _validate_bounded_str(self.process_recovery)
        _validate_bounded_str(self.follow_label)
        _validate_bounded_str(self.follow_disabled_reason)
        _validate_bounded_str(self.launch_reason)
        _validate_bounded_str(self.list_row_label)
        _validate_bounded_str(self.list_row_badges)
        _validate_bounded_str(self.session_detail_title)
        _validate_bounded_str(self.runtime_line)
        _validate_bounded_str(self.session_line)

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "runtime_configured": self.runtime_configured,
            "has_session_payload": self.has_session_payload,
            "process_status": self.process_status,
            "display_process_status": self.display_process_status,
            "title_state": self.title_state,
            "state_summary": self.state_summary,
            "runtime_id": self.runtime_id,
            "runtime_display_name": self.runtime_display_name,
            "runtime_version": self.runtime_version,
            "session_id": self.session_id,
            "session_display_name": self.session_display_name,
            "session_status": self.session_status,
            "process_id": self.process_id,
            "started_at": self.started_at,
            "command_display": self.command_display,
            "launch_available": self.launch_available,
            "stop_available": self.stop_available,
            "process_recovery": self.process_recovery,
            "follow_label": self.follow_label,
            "follow_disabled_reason": self.follow_disabled_reason,
            "launch_reason": self.launch_reason,
            "list_row_label": self.list_row_label,
            "list_row_badges": self.list_row_badges,
            "session_detail_title": self.session_detail_title,
            "runtime_line": self.runtime_line,
            "session_line": self.session_line,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> ACPSnapshotResponse:
        obj = _validate_exact_keys(payload, _SNAPSHOT_KEYS)
        schema_version = obj["schema_version"]
        if type(schema_version) is not int or schema_version < 0:
            raise ControlProtocolError("invalid_payload_field")
        if schema_version != ACP_PROTOCOL_SCHEMA_VERSION:
            raise ControlProtocolError("unsupported_acp_schema_version")
        parsed = cls(
            schema_version=schema_version,
            revision=obj["revision"],
            runtime_configured=obj["runtime_configured"],
            has_session_payload=obj["has_session_payload"],
            process_status=obj["process_status"],
            display_process_status=obj["display_process_status"],
            title_state=obj["title_state"],
            state_summary=obj["state_summary"],
            runtime_id=obj["runtime_id"],
            runtime_display_name=obj["runtime_display_name"],
            runtime_version=obj["runtime_version"],
            session_id=obj["session_id"],
            session_display_name=obj["session_display_name"],
            session_status=obj["session_status"],
            process_id=obj["process_id"],
            started_at=obj["started_at"],
            command_display=obj["command_display"],
            launch_available=obj["launch_available"],
            stop_available=obj["stop_available"],
            process_recovery=obj["process_recovery"],
            follow_label=obj["follow_label"],
            follow_disabled_reason=obj["follow_disabled_reason"],
            launch_reason=obj["launch_reason"],
            list_row_label=obj["list_row_label"],
            list_row_badges=obj["list_row_badges"],
            session_detail_title=obj["session_detail_title"],
            runtime_line=obj["runtime_line"],
            session_line=obj["session_line"],
        )
        parsed.validate()
        return parsed

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> ACPSnapshotResponse:
        if message.message_type != "acp.snapshot.response":
            raise ControlProtocolError("unsupported_type")
        return cls.from_payload(message.payload)


@dataclass(frozen=True, slots=True)
class ACPCommandRequest:
    action: str
    title: str | None = None

    def validate(self) -> None:
        if not isinstance(self.action, str) or self.action not in VALID_ACP_ACTIONS:
            raise ControlProtocolError("invalid_acp_action")
        if self.action in {"launch", "restart"}:
            if self.title is not None:
                _validate_acp_title(self.title)
        elif self.title is not None:
            raise ControlProtocolError("invalid_payload_field")

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        payload: dict[str, Any] = {"action": self.action}
        if self.title is not None:
            payload["title"] = self.title.strip()
        return payload

    def to_control_message(
        self, request_id: str, deadline_ms: int | None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "acp.command.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> ACPCommandRequest:
        if message.message_type != "acp.command.request":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload,
            frozenset({"action"}),
            frozenset({"title"}),
        )
        action = obj["action"]
        if not isinstance(action, str) or action not in VALID_ACP_ACTIONS:
            raise ControlProtocolError("invalid_acp_action")
        if not frozenset(obj).issubset(_ALLOWED_COMMAND_KEYS[action]):
            raise ControlProtocolError("invalid_payload_field")
        title = _validate_acp_title(obj["title"]) if "title" in obj else None
        parsed = cls(action=action, title=title)
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class ACPCommandResponse:
    action: str
    accepted: bool
    revision: int
    status: str
    message: str
    severity: str
    snapshot: ACPSnapshotResponse | None = None
    follow_intent: ACPConsoleFollowIntentPayload | None = None
    reason: str | None = None

    def validate(self) -> None:
        if not isinstance(self.action, str) or self.action not in VALID_ACP_ACTIONS:
            raise ControlProtocolError("invalid_acp_action")
        _validate_bool(self.accepted)
        _validate_non_neg_int(self.revision)
        _validate_process_status(self.status)
        _validate_bounded_str(self.message)
        if not isinstance(self.severity, str) or self.severity not in VALID_ACP_SEVERITIES:
            raise ControlProtocolError("invalid_payload_field")
        if self.reason is not None:
            _validate_acp_reason(self.reason)
        if self.snapshot is not None:
            self.snapshot.validate()
            if self.snapshot.revision != self.revision:
                raise ControlProtocolError("invalid_payload_field")
        if self.follow_intent is not None:
            if self.action != "follow_in_console" or not self.accepted:
                raise ControlProtocolError("invalid_payload_field")
            self.follow_intent.validate()
        if self.action == "follow_in_console" and self.accepted and self.follow_intent is None:
            raise ControlProtocolError("invalid_payload_field")
        if self.action == "refresh" and self.accepted and self.snapshot is None:
            raise ControlProtocolError("invalid_payload_field")

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        payload: dict[str, Any] = {
            "action": self.action,
            "accepted": self.accepted,
            "revision": self.revision,
            "status": self.status,
            "message": self.message,
            "severity": self.severity,
        }
        if self.snapshot is not None:
            payload["snapshot"] = self.snapshot.to_payload()
        if self.follow_intent is not None:
            payload["follow_intent"] = self.follow_intent.to_payload()
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> ACPCommandResponse:
        if message.message_type != "acp.command.response":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload,
            frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
            frozenset({"snapshot", "follow_intent", "reason"}),
        )
        action = obj["action"]
        if not isinstance(action, str) or action not in VALID_ACP_ACTIONS:
            raise ControlProtocolError("invalid_acp_action")
        accepted = _validate_bool(obj["accepted"])
        snapshot = (
            ACPSnapshotResponse.from_payload(obj["snapshot"])
            if "snapshot" in obj
            else None
        )
        follow_intent: ACPConsoleFollowIntentPayload | None = None
        if "follow_intent" in obj:
            if action != "follow_in_console" or not accepted:
                raise ControlProtocolError("invalid_payload_field")
            follow_intent = ACPConsoleFollowIntentPayload.from_payload(
                obj["follow_intent"]
            )
        parsed = cls(
            action=action,
            accepted=accepted,
            revision=obj["revision"],
            status=obj["status"],
            message=obj["message"],
            severity=obj["severity"],
            snapshot=snapshot,
            follow_intent=follow_intent,
            reason=obj.get("reason"),
        )
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class ACPChangedEvent:
    """Content-free coalescable change notification for ACP (ADR-385 Rule 4)."""

    revision: int
    process_status: str
    runtime_configured: bool
    has_session_payload: bool
    session_id: str

    def __post_init__(self) -> None:
        _validate_non_neg_int(self.revision)
        _validate_process_status(self.process_status)
        _validate_bool(self.runtime_configured)
        _validate_bool(self.has_session_payload)
        validate_acp_identifier(
            self.session_id, allow_empty=True, err_code="invalid_acp_session_id"
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "process_status": self.process_status,
            "runtime_configured": self.runtime_configured,
            "has_session_payload": self.has_session_payload,
            "session_id": self.session_id,
        }

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "acp.changed",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> ACPChangedEvent:
        if message.message_type != "acp.changed":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload,
            frozenset(
                {
                    "revision",
                    "process_status",
                    "runtime_configured",
                    "has_session_payload",
                    "session_id",
                }
            ),
        )
        return cls(
            revision=obj["revision"],
            process_status=obj["process_status"],
            runtime_configured=obj["runtime_configured"],
            has_session_payload=obj["has_session_payload"],
            session_id=obj["session_id"],
        )


def serialize_acp_snapshot(snapshot: ACPViewSnapshot) -> ACPSnapshotResponse:
    """Serialize an :class:`ACPViewSnapshot` to a bounded canonical v3 response."""
    response = ACPSnapshotResponse(
        schema_version=ACP_PROTOCOL_SCHEMA_VERSION,
        revision=snapshot.revision,
        runtime_configured=bool(snapshot.runtime_configured),
        has_session_payload=bool(snapshot.has_session_payload),
        process_status=snapshot.process_status,
        display_process_status=_truncate_utf8(snapshot.display_process_status),
        title_state=_truncate_utf8(snapshot.title_state),
        state_summary=_truncate_utf8(snapshot.state_summary),
        runtime_id=_project_wire_id(snapshot.runtime_id, allow_empty=True),
        runtime_display_name=_truncate_utf8(snapshot.runtime_display_name),
        runtime_version=_truncate_utf8(snapshot.runtime_version),
        session_id=_project_wire_id(snapshot.session_id, allow_empty=True),
        session_display_name=_truncate_utf8(snapshot.session_display_name),
        session_status=_truncate_utf8(snapshot.session_status),
        process_id=snapshot.process_id,
        started_at=(
            _truncate_utf8(snapshot.started_at)
            if snapshot.started_at is not None
            else None
        ),
        command_display=_truncate_utf8(snapshot.command_display),
        launch_available=bool(snapshot.launch_available),
        stop_available=bool(snapshot.stop_available),
        process_recovery=_truncate_utf8(snapshot.process_recovery),
        follow_label=_truncate_utf8(snapshot.follow_label),
        follow_disabled_reason=_truncate_utf8(snapshot.follow_disabled_reason),
        launch_reason=_truncate_utf8(snapshot.launch_reason),
        list_row_label=_truncate_utf8(snapshot.list_row_label),
        list_row_badges=_truncate_utf8(snapshot.list_row_badges),
        session_detail_title=_truncate_utf8(snapshot.session_detail_title),
        runtime_line=_truncate_utf8(snapshot.runtime_line),
        session_line=_truncate_utf8(snapshot.session_line),
    )
    response.validate()
    return response


def serialize_follow_intent(
    intent: ACPConsoleFollowIntent | None,
) -> ACPConsoleFollowIntentPayload | None:
    if intent is None:
        return None
    wire = ACPConsoleFollowIntentPayload(
        destination=intent.destination,
        target_id=_project_wire_id(
            intent.target_id,
            allow_empty=False,
            max_chars=MAX_ACP_TARGET_ID_CHARS,
        ),
        session_id=_project_wire_id(intent.session_id, allow_empty=False),
        runtime_id=_project_wire_id(intent.runtime_id, allow_empty=True),
        runtime_label=_truncate_utf8(intent.runtime_label),
        title=_truncate_utf8(intent.title),
        status=_truncate_utf8(intent.status),
    )
    wire.validate()
    return wire


def _serialize_command_result(result: ACPCommandResult) -> ACPCommandResponse:
    reason: str | None = None
    if result.reason is not None:
        reason = _project_wire_id(result.reason, allow_empty=False)[
            :MAX_ACP_REASON_CHARS
        ]
    wire_snap = serialize_acp_snapshot(result.snapshot)
    resp = ACPCommandResponse(
        action=result.action,
        accepted=bool(result.accepted),
        revision=wire_snap.revision,
        status=result.status,
        message=_truncate_utf8(result.message),
        severity=result.severity,
        snapshot=wire_snap,
        follow_intent=serialize_follow_intent(result.follow_intent),
        reason=reason,
    )
    resp.validate()
    return resp


class ACPProtocolHandler:
    """Protocol dispatcher translating ``acp.*`` frames onto :class:`ACPViewService`."""

    def __init__(self, service: ACPViewService) -> None:
        self._service = service

    @property
    def service(self) -> ACPViewService:
        return self._service

    def changed_event_from_snapshot(self, snap: ACPViewSnapshot) -> ACPChangedEvent:
        wire_snap = serialize_acp_snapshot(snap)
        return ACPChangedEvent(
            revision=wire_snap.revision,
            process_status=wire_snap.process_status,
            runtime_configured=wire_snap.runtime_configured,
            has_session_payload=wire_snap.has_session_payload,
            session_id=wire_snap.session_id,
        )

    def handle_message(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "acp.snapshot.request":
            return self._handle_snapshot(message)
        if message.message_type == "acp.command.request":
            return self._handle_command(message)
        raise ControlProtocolError("unsupported_type")

    async def handle_message_async(self, message: ControlMessage) -> ControlMessage:
        """Async adapter for ``CanvasControlClient`` offloading blocking process calls."""
        if message.message_type == "acp.snapshot.request":
            ACPSnapshotRequest.from_control_message(message)
            return await asyncio.to_thread(self._handle_snapshot, message)
        if message.message_type == "acp.command.request":
            req = ACPCommandRequest.from_control_message(message)
            if req.action == "follow_in_console":
                return self._handle_command(message)
            return await asyncio.to_thread(self._handle_command, message)
        raise ControlProtocolError("unsupported_type")

    def _handle_snapshot(self, message: ControlMessage) -> ControlMessage:
        ACPSnapshotRequest.from_control_message(message)
        snap = self._service.snapshot()
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "acp.snapshot.response",
            message.request_id,
            None,
            serialize_acp_snapshot(snap).to_payload(),
        )

    def _handle_command(self, message: ControlMessage) -> ControlMessage:
        req = ACPCommandRequest.from_control_message(message)
        if req.action == "launch":
            result = self._service.launch(title=req.title or DEFAULT_ACP_SESSION_TITLE)
        elif req.action == "restart":
            result = self._service.restart(title=req.title or DEFAULT_ACP_SESSION_TITLE)
        elif req.action == "stop":
            result = self._service.stop()
        elif req.action == "follow_in_console":
            result = self._service.follow_in_console()
        else:
            result = self._service.refresh()
        resp = _serialize_command_result(result)
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "acp.command.response",
            message.request_id,
            None,
            resp.to_payload(),
        )


def export_acp_protocol_fixtures() -> dict[str, dict[str, Any]]:
    """Build the canonical deterministic golden ACP protocol fixtures."""
    configured_state = ACPRuntimeSessionState(
        runtime_id="local-acp-runtime",
        runtime_label="Local ACP Runtime",
        runtime_version="1.2.0",
    )
    state_box: dict[str, Any] = {
        "session": configured_state,
        "status": "configured",
        "launch_available": True,
        "stop_available": False,
        "recovery": "ACP runtime is configured.",
    }

    def _read_proc() -> dict[str, Any]:
        return {
            "status": state_box["status"],
            "launch_available": state_box["launch_available"],
            "stop_available": state_box["stop_available"],
            "recovery": state_box["recovery"],
            "command_display": "acp-agent --stdio",
        }

    def _start(*, title: str = DEFAULT_ACP_SESSION_TITLE) -> ACPRuntimeProcessResult:
        launched = ACPRuntimeSessionState(
            runtime_id="local-acp-runtime",
            runtime_label="Local ACP Runtime",
            runtime_version="1.2.0",
            session_id="acp-session-001",
            session_title=title,
            session_status="running",
            session_payload={
                "pid": 4242,
                "started_at": "2026-12-29T23:00:00+00:00",
                "command": "acp-agent --stdio",
            },
        )
        state_box["session"] = launched
        state_box["status"] = "running"
        state_box["launch_available"] = False
        state_box["stop_available"] = True
        state_box["recovery"] = "ACP runtime is running."
        return ACPRuntimeProcessResult(
            status=ACPRuntimeProcessStatus.RUNNING,
            recovery="ACP runtime is running.",
            session_state=launched,
        )

    service = ACPViewService(
        read_session_state=lambda: state_box["session"],
        read_explicit_session_state=lambda: state_box["session"],
        write_session_state=lambda s: state_box.__setitem__("session", s),
        read_process_snapshot=_read_proc,
        start_runtime_session=_start,
    )
    handler = ACPProtocolHandler(service)

    snap_req = ACPSnapshotRequest().to_control_message(
        "acp-snap-1", FIXTURE_REQUEST_DEADLINE_MS
    )
    snap_resp = handler.handle_message(snap_req)

    cmd_req = ACPCommandRequest(
        action="launch", title="ACP Coding Agent"
    ).to_control_message("acp-cmd-1", FIXTURE_REQUEST_DEADLINE_MS)
    cmd_resp = handler.handle_message(cmd_req)

    follow_req = ACPCommandRequest(action="follow_in_console").to_control_message(
        "acp-follow-1", FIXTURE_REQUEST_DEADLINE_MS
    )
    follow_resp = handler.handle_message(follow_req)

    changed_evt = handler.changed_event_from_snapshot(
        service.snapshot()
    ).to_control_message("acp-evt-1")

    messages = {
        "acp_snapshot_response.json": snap_resp,
        "acp_command_request.json": cmd_req,
        "acp_command_response.json": cmd_resp,
        "acp_command_follow_response.json": follow_resp,
        "acp_changed.json": changed_evt,
    }
    return {
        name: json.loads(encode_control_frame(msg)[4:].decode("utf-8"))
        for name, msg in messages.items()
    }
