"""Typed protocol surface and fixture exporter for the Plugins destination (ADR-385 Rule 5 Step 2).

Uses ``tldw_chatbook.Canvas.control_protocol`` v3 framing and envelopes directly
(ADR-385 Rule 4: zero second framing). Strictly Textual-free and app-free, with
typed Python decoders/validators mirroring ``shell-rs/src/plugins_protocol.rs`` 1:1.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
    encode_control_frame,
)
from tldw_chatbook.Plugins.plugins_view_service import (
    VALID_PLUGINS_VIEWS_SET,
    PluginsCommandResult,
    PluginsViewService,
    PluginsViewSnapshot,
)

#: Version of the Plugins destination payload schema carried inside ControlMessage.
PLUGINS_PROTOCOL_SCHEMA_VERSION = 1

#: Upper bound on Plugins wire identifier lengths in Unicode scalar values.
#: Matches real ``Installation.installation_id`` / ``CatalogEntry.identity`` ceiling (256).
MAX_PLUGINS_ID_CHARS = 256

#: Upper bound on Plugins search query length in Unicode scalar values (matching Input max_length).
MAX_PLUGINS_QUERY_CHARS = 1024

#: Upper bound on Plugins command refusal reason length in Unicode scalar values.
MAX_PLUGINS_REASON_CHARS = 128

#: Upper bound on page index in requests/snapshots.
MAX_PLUGINS_PAGE = 10_000

#: Upper bound on rows per snapshot page.
MAX_PLUGINS_ROWS = 100

#: Upper bound on action entries per snapshot.
MAX_PLUGINS_ACTIONS = 16

#: Per-string UTF-8 byte ceiling for short display strings in Plugins snapshots/responses.
MAX_PLUGINS_TEXT_BYTES = 4096

#: UTF-8 byte ceiling for detail_text and readme_text payloads.
MAX_PLUGINS_DOCUMENT_BYTES = 65_536

#: Deterministic positive epoch-ms deadline emitted in golden request fixtures.
FIXTURE_REQUEST_DEADLINE_MS = 1_900_000_006_000

#: Supported Plugins command action names.
VALID_PLUGINS_ACTIONS: frozenset[str] = frozenset(
    {
        "set_view",
        "set_query",
        "set_page",
        "select_item",
        "refresh_source",
        "read_readme",
        "refresh",
    }
)

#: Supported severity values on command responses.
VALID_PLUGINS_SEVERITIES: frozenset[str] = frozenset(
    {"information", "warning", "error"}
)

#: Supported status values on command responses.
VALID_PLUGINS_STATUSES: frozenset[str] = frozenset({"ok", "declined", "error"})

#: Allowed payload keys per Plugins command action (strict per-action schema parity with Rust).
_ALLOWED_COMMAND_KEYS: dict[str, frozenset[str]] = {
    "set_view": frozenset({"action", "view"}),
    "set_query": frozenset({"action", "query"}),
    "set_page": frozenset({"action", "page"}),
    "select_item": frozenset({"action", "item_id"}),
    "refresh_source": frozenset({"action", "source_id"}),
    "read_readme": frozenset({"action", "installation_id"}),
    "refresh": frozenset({"action"}),
}

_U64_MAX = (1 << 64) - 1


def _has_control_chars(value: str) -> bool:
    """Reject C0 (< 0x20), DEL (0x7F), and C1 (0x80..=0x9F) control characters."""
    return any(
        ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F for ch in value
    )


def validate_plugins_identifier(
    value: Any,
    *,
    allow_empty: bool = False,
    max_chars: int = MAX_PLUGINS_ID_CHARS,
    err_code: str = "invalid_payload_field",
) -> str:
    """Validate a bounded, control-free Plugins wire identifier."""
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
    max_chars: int = MAX_PLUGINS_ID_CHARS,
) -> str:
    """Return ``raw_id`` unchanged when wire-safe, or a deterministic bounded hash id."""
    if not raw_id:
        return "" if allow_empty else "pid:empty"
    if len(raw_id) <= max_chars and not _has_control_chars(raw_id):
        return raw_id
    digest = hashlib.sha256(
        raw_id.encode("utf-8", errors="surrogatepass")
    ).hexdigest()[:24]
    return f"pid:{digest}"


def _validate_plugins_view(value: Any) -> str:
    if not isinstance(value, str) or value not in VALID_PLUGINS_VIEWS_SET:
        raise ControlProtocolError("invalid_plugins_view")
    return value


def _validate_plugins_query(value: Any) -> str:
    if (
        not isinstance(value, str)
        or len(value) > MAX_PLUGINS_QUERY_CHARS
        or _has_control_chars(value)
    ):
        raise ControlProtocolError("invalid_plugins_query")
    return value


def _validate_plugins_reason(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not (1 <= len(value) <= MAX_PLUGINS_REASON_CHARS)
        or _has_control_chars(value)
    ):
        raise ControlProtocolError("invalid_payload_field")
    return value


def _validate_bounded_str(
    value: Any, *, max_bytes: int = MAX_PLUGINS_TEXT_BYTES
) -> str:
    if not isinstance(value, str) or len(value.encode("utf-8")) > max_bytes:
        raise ControlProtocolError("invalid_payload_field")
    return value


def _truncate_utf8(value: str, *, max_bytes: int = MAX_PLUGINS_TEXT_BYTES) -> str:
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


_ROW_KEYS: frozenset[str] = frozenset(
    {
        "item_id",
        "label",
        "source_id",
        "badge",
        "support",
        "effective_active",
        "trusted",
        "cached",
        "stale",
    }
)

_ACTION_KEYS: frozenset[str] = frozenset({"action", "label", "enabled", "visible"})

_SNAPSHOT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "revision",
        "view",
        "query",
        "page",
        "has_previous",
        "has_next",
        "workspace_id",
        "workspace_label",
        "scope_line",
        "status_line",
        "authority_status",
        "stale_cache",
        "plugin_rows",
        "selected_item_id",
        "detail_text",
        "readme_text",
        "plugin_actions",
    }
)


@dataclass(frozen=True, slots=True)
class PluginsRowPayload:
    item_id: str
    label: str
    source_id: str
    badge: str
    support: str
    effective_active: bool
    trusted: bool
    cached: bool
    stale: bool

    def validate(self) -> None:
        validate_plugins_identifier(
            self.item_id, err_code="invalid_plugins_item_id"
        )
        _validate_bounded_str(self.label)
        validate_plugins_identifier(
            self.source_id, allow_empty=True, err_code="invalid_plugins_source_id"
        )
        _validate_bounded_str(self.badge)
        _validate_bounded_str(self.support)
        _validate_bool(self.effective_active)
        _validate_bool(self.trusted)
        _validate_bool(self.cached)
        _validate_bool(self.stale)

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "item_id": self.item_id,
            "label": self.label,
            "source_id": self.source_id,
            "badge": self.badge,
            "support": self.support,
            "effective_active": self.effective_active,
            "trusted": self.trusted,
            "cached": self.cached,
            "stale": self.stale,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> PluginsRowPayload:
        obj = _validate_exact_keys(payload, _ROW_KEYS)
        parsed = cls(
            item_id=obj["item_id"],
            label=obj["label"],
            source_id=obj["source_id"],
            badge=obj["badge"],
            support=obj["support"],
            effective_active=obj["effective_active"],
            trusted=obj["trusted"],
            cached=obj["cached"],
            stale=obj["stale"],
        )
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class PluginsActionPayload:
    action: str
    label: str
    enabled: bool
    visible: bool

    def validate(self) -> None:
        if not isinstance(self.action, str) or self.action not in VALID_PLUGINS_ACTIONS:
            raise ControlProtocolError("invalid_plugins_action")
        _validate_bounded_str(self.label)
        _validate_bool(self.enabled)
        _validate_bool(self.visible)

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "action": self.action,
            "label": self.label,
            "enabled": self.enabled,
            "visible": self.visible,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> PluginsActionPayload:
        obj = _validate_exact_keys(payload, _ACTION_KEYS)
        parsed = cls(
            action=obj["action"],
            label=obj["label"],
            enabled=obj["enabled"],
            visible=obj["visible"],
        )
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class PluginsSnapshotRequest:
    refresh: bool | None = None

    def validate(self) -> None:
        if self.refresh is not None:
            _validate_bool(self.refresh)

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        out: dict[str, Any] = {}
        if self.refresh is not None:
            out["refresh"] = self.refresh
        return out

    def to_control_message(
        self, request_id: str, deadline_ms: int | None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "plugins.snapshot.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> PluginsSnapshotRequest:
        if message.message_type != "plugins.snapshot.request":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload, frozenset(), frozenset({"refresh"})
        )
        parsed = cls(refresh=obj.get("refresh"))
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class PluginsSnapshotResponse:
    schema_version: int
    revision: int
    view: str
    query: str
    page: int
    has_previous: bool
    has_next: bool
    workspace_id: str | None
    workspace_label: str
    scope_line: str
    status_line: str
    authority_status: str
    stale_cache: bool
    plugin_rows: tuple[PluginsRowPayload, ...]
    selected_item_id: str | None
    detail_text: str
    readme_text: str
    plugin_actions: tuple[PluginsActionPayload, ...]

    def validate(self) -> None:
        ver = _validate_non_neg_int(self.schema_version)
        if ver != PLUGINS_PROTOCOL_SCHEMA_VERSION:
            raise ControlProtocolError("unsupported_plugins_schema_version")
        _validate_non_neg_int(self.revision)
        _validate_plugins_view(self.view)
        _validate_plugins_query(self.query)
        _validate_non_neg_int(self.page, max_value=MAX_PLUGINS_PAGE)
        _validate_bool(self.has_previous)
        _validate_bool(self.has_next)
        if self.workspace_id is not None:
            validate_plugins_identifier(
                self.workspace_id, err_code="invalid_plugins_workspace_id"
            )
        _validate_bounded_str(self.workspace_label)
        _validate_bounded_str(self.scope_line)
        _validate_bounded_str(self.status_line)
        _validate_bounded_str(self.authority_status)
        _validate_bool(self.stale_cache)
        if len(self.plugin_rows) > MAX_PLUGINS_ROWS:
            raise ControlProtocolError("invalid_payload_field")
        seen_ids: set[str] = set()
        for row in self.plugin_rows:
            row.validate()
            if row.item_id in seen_ids:
                raise ControlProtocolError("invalid_plugins_item_id")
            seen_ids.add(row.item_id)
        if self.selected_item_id is not None:
            validate_plugins_identifier(
                self.selected_item_id, err_code="invalid_plugins_item_id"
            )
            if self.selected_item_id not in seen_ids:
                raise ControlProtocolError("invalid_plugins_item_id")
        _validate_bounded_str(self.detail_text, max_bytes=MAX_PLUGINS_DOCUMENT_BYTES)
        _validate_bounded_str(self.readme_text, max_bytes=MAX_PLUGINS_DOCUMENT_BYTES)
        if len(self.plugin_actions) > MAX_PLUGINS_ACTIONS:
            raise ControlProtocolError("invalid_payload_field")
        for action in self.plugin_actions:
            action.validate()

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "view": self.view,
            "query": self.query,
            "page": self.page,
            "has_previous": self.has_previous,
            "has_next": self.has_next,
            "workspace_id": self.workspace_id,
            "workspace_label": self.workspace_label,
            "scope_line": self.scope_line,
            "status_line": self.status_line,
            "authority_status": self.authority_status,
            "stale_cache": self.stale_cache,
            "plugin_rows": [r.to_payload() for r in self.plugin_rows],
            "selected_item_id": self.selected_item_id,
            "detail_text": self.detail_text,
            "readme_text": self.readme_text,
            "plugin_actions": [a.to_payload() for a in self.plugin_actions],
        }

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "plugins.snapshot.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_service_snapshot(
        cls,
        snap: PluginsViewSnapshot,
        *,
        wire_to_raw_out: dict[str, str] | None = None,
    ) -> PluginsSnapshotResponse:
        projected_rows: list[PluginsRowPayload] = []
        id_map: dict[str, str] = {}
        used_wire_ids: set[str] = set()
        for idx, row in enumerate(snap.rows[:MAX_PLUGINS_ROWS]):
            base_wire_id = _project_wire_id(row.item_id, allow_empty=False)
            wire_id = base_wire_id
            if wire_id in used_wire_ids:
                suffix = f"#{idx}"
                wire_id = f"{base_wire_id[: MAX_PLUGINS_ID_CHARS - len(suffix)]}{suffix}"
                while wire_id in used_wire_ids:
                    idx += 1
                    suffix = f"#{idx}"
                    wire_id = f"{base_wire_id[: MAX_PLUGINS_ID_CHARS - len(suffix)]}{suffix}"
            used_wire_ids.add(wire_id)
            if row.item_id not in id_map:
                id_map[row.item_id] = wire_id
            if wire_to_raw_out is not None:
                wire_to_raw_out[wire_id] = row.item_id
            wire_source_id = _project_wire_id(row.source_id, allow_empty=True)
            if wire_to_raw_out is not None and wire_source_id:
                wire_to_raw_out[wire_source_id] = row.source_id
            projected_rows.append(
                PluginsRowPayload(
                    item_id=wire_id,
                    label=_truncate_utf8(row.label),
                    source_id=wire_source_id,
                    badge=_truncate_utf8(row.badge),
                    support=_truncate_utf8(row.support),
                    effective_active=bool(row.effective_active),
                    trusted=bool(row.trusted),
                    cached=bool(row.cached),
                    stale=bool(row.stale),
                )
            )
        selected_wire_id = (
            id_map.get(snap.selected_item_id)
            if snap.selected_item_id is not None
            else None
        )
        ws_wire_id = (
            _project_wire_id(snap.workspace_id, allow_empty=False)
            if snap.workspace_id is not None
            else None
        )
        projected_actions = tuple(
            PluginsActionPayload(
                action=act.action,
                label=_truncate_utf8(act.label),
                enabled=bool(act.enabled),
                visible=bool(act.visible),
            )
            for act in snap.actions[:MAX_PLUGINS_ACTIONS]
        )
        clean_query = "".join(
            ch for ch in snap.query if not _has_control_chars(ch)
        )[:MAX_PLUGINS_QUERY_CHARS]
        parsed = cls(
            schema_version=PLUGINS_PROTOCOL_SCHEMA_VERSION,
            revision=snap.revision,
            view=snap.view,
            query=clean_query,
            page=min(snap.page, MAX_PLUGINS_PAGE),
            has_previous=bool(snap.has_previous),
            has_next=bool(snap.has_next),
            workspace_id=ws_wire_id,
            workspace_label=_truncate_utf8(snap.workspace_label),
            scope_line=_truncate_utf8(snap.scope_line),
            status_line=_truncate_utf8(snap.status_line),
            authority_status=_truncate_utf8(snap.authority_status),
            stale_cache=bool(snap.stale_cache),
            plugin_rows=tuple(projected_rows),
            selected_item_id=selected_wire_id,
            detail_text=_truncate_utf8(
                snap.detail_text, max_bytes=MAX_PLUGINS_DOCUMENT_BYTES
            ),
            readme_text=_truncate_utf8(
                snap.readme_text, max_bytes=MAX_PLUGINS_DOCUMENT_BYTES
            ),
            plugin_actions=projected_actions,
        )
        parsed.validate()
        return parsed

    @classmethod
    def from_payload(cls, payload: Any) -> PluginsSnapshotResponse:
        obj = _validate_exact_keys(payload, _SNAPSHOT_KEYS)
        # Validate schema_version before nested row/action decoding (parity with Rust).
        ver = _validate_non_neg_int(obj["schema_version"])
        if ver != PLUGINS_PROTOCOL_SCHEMA_VERSION:
            raise ControlProtocolError("unsupported_plugins_schema_version")
        raw_rows = obj["plugin_rows"]
        if not isinstance(raw_rows, list):
            raise ControlProtocolError("invalid_payload_field")
        raw_actions = obj["plugin_actions"]
        if not isinstance(raw_actions, list):
            raise ControlProtocolError("invalid_payload_field")
        parsed = cls(
            schema_version=obj["schema_version"],
            revision=obj["revision"],
            view=obj["view"],
            query=obj["query"],
            page=obj["page"],
            has_previous=obj["has_previous"],
            has_next=obj["has_next"],
            workspace_id=obj["workspace_id"],
            workspace_label=obj["workspace_label"],
            scope_line=obj["scope_line"],
            status_line=obj["status_line"],
            authority_status=obj["authority_status"],
            stale_cache=obj["stale_cache"],
            plugin_rows=tuple(PluginsRowPayload.from_payload(r) for r in raw_rows),
            selected_item_id=obj["selected_item_id"],
            detail_text=obj["detail_text"],
            readme_text=obj["readme_text"],
            plugin_actions=tuple(
                PluginsActionPayload.from_payload(a) for a in raw_actions
            ),
        )
        parsed.validate()
        return parsed

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> PluginsSnapshotResponse:
        if message.message_type != "plugins.snapshot.response":
            raise ControlProtocolError("unsupported_type")
        return cls.from_payload(message.payload)


@dataclass(frozen=True, slots=True)
class PluginsCommandRequest:
    action: str
    view: str | None = None
    query: str | None = None
    page: int | None = None
    item_id: str | None = None
    source_id: str | None = None
    installation_id: str | None = None

    def validate(self) -> None:
        if not isinstance(self.action, str) or self.action not in VALID_PLUGINS_ACTIONS:
            raise ControlProtocolError("invalid_plugins_action")
        present = {"action"}
        if self.view is not None:
            present.add("view")
        if self.query is not None:
            present.add("query")
        if self.page is not None:
            present.add("page")
        if self.item_id is not None:
            present.add("item_id")
        if self.source_id is not None:
            present.add("source_id")
        if self.installation_id is not None:
            present.add("installation_id")

        allowed = _ALLOWED_COMMAND_KEYS[self.action]
        if present - allowed:
            raise ControlProtocolError("unknown_payload_field")

        if self.action == "set_view":
            if self.view is None:
                raise ControlProtocolError("missing_payload_field")
            _validate_plugins_view(self.view)
        elif self.action == "set_query":
            if self.query is None:
                raise ControlProtocolError("missing_payload_field")
            _validate_plugins_query(self.query)
        elif self.action == "set_page":
            if self.page is None:
                raise ControlProtocolError("missing_payload_field")
            _validate_non_neg_int(self.page, max_value=MAX_PLUGINS_PAGE)
        elif self.action == "select_item":
            if self.item_id is not None:
                validate_plugins_identifier(
                    self.item_id,
                    allow_empty=True,
                    err_code="invalid_plugins_item_id",
                )
        elif self.action == "refresh_source":
            if self.source_id is not None:
                validate_plugins_identifier(
                    self.source_id, err_code="invalid_plugins_source_id"
                )
        elif self.action == "read_readme":
            if self.installation_id is not None:
                validate_plugins_identifier(
                    self.installation_id, err_code="invalid_plugins_item_id"
                )

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        out: dict[str, Any] = {"action": self.action}
        if self.view is not None:
            out["view"] = self.view
        if self.query is not None:
            out["query"] = self.query
        if self.page is not None:
            out["page"] = self.page
        if self.item_id is not None:
            out["item_id"] = self.item_id
        if self.source_id is not None:
            out["source_id"] = self.source_id
        if self.installation_id is not None:
            out["installation_id"] = self.installation_id
        return out

    def to_control_message(
        self, request_id: str, deadline_ms: int | None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "plugins.command.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> PluginsCommandRequest:
        if message.message_type != "plugins.command.request":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload,
            frozenset({"action"}),
            frozenset(
                {"view", "query", "page", "item_id", "source_id", "installation_id"}
            ),
        )
        parsed = cls(
            action=obj["action"],
            view=obj.get("view"),
            query=obj.get("query"),
            page=obj.get("page"),
            item_id=obj.get("item_id"),
            source_id=obj.get("source_id"),
            installation_id=obj.get("installation_id"),
        )
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class PluginsCommandResponse:
    action: str
    accepted: bool
    revision: int
    status: str
    message: str
    severity: str
    snapshot: PluginsSnapshotResponse | None = None
    reason: str | None = None

    def validate(self) -> None:
        if not isinstance(self.action, str) or self.action not in VALID_PLUGINS_ACTIONS:
            raise ControlProtocolError("invalid_plugins_action")
        _validate_bool(self.accepted)
        _validate_non_neg_int(self.revision)
        if not isinstance(self.status, str) or self.status not in VALID_PLUGINS_STATUSES:
            raise ControlProtocolError("invalid_payload_field")
        _validate_bounded_str(self.message)
        if (
            not isinstance(self.severity, str)
            or self.severity not in VALID_PLUGINS_SEVERITIES
        ):
            raise ControlProtocolError("invalid_payload_field")
        if self.snapshot is not None:
            self.snapshot.validate()
            if self.snapshot.revision != self.revision:
                raise ControlProtocolError("invalid_payload_field")
        if self.reason is not None:
            _validate_plugins_reason(self.reason)
        if self.accepted and self.reason is not None:
            raise ControlProtocolError("invalid_payload_field")

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        out: dict[str, Any] = {
            "action": self.action,
            "accepted": self.accepted,
            "revision": self.revision,
            "status": self.status,
            "message": self.message,
            "severity": self.severity,
        }
        if self.snapshot is not None:
            out["snapshot"] = self.snapshot.to_payload()
        if self.reason is not None:
            out["reason"] = self.reason
        return out

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "plugins.command.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_command_result(
        cls,
        result: PluginsCommandResult,
        *,
        wire_to_raw_out: dict[str, str] | None = None,
    ) -> PluginsCommandResponse:
        snap_payload = PluginsSnapshotResponse.from_service_snapshot(
            result.snapshot, wire_to_raw_out=wire_to_raw_out
        )
        reason = None if result.accepted else result.reason
        parsed = cls(
            action=result.action,
            accepted=bool(result.accepted),
            revision=snap_payload.revision,
            status=result.status,
            message=_truncate_utf8(result.message),
            severity=result.severity,
            snapshot=snap_payload,
            reason=reason,
        )
        parsed.validate()
        return parsed

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> PluginsCommandResponse:
        if message.message_type != "plugins.command.response":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload,
            frozenset(
                {"action", "accepted", "revision", "status", "message", "severity"}
            ),
            frozenset({"snapshot", "reason"}),
        )
        snap = (
            PluginsSnapshotResponse.from_payload(obj["snapshot"])
            if "snapshot" in obj
            else None
        )
        parsed = cls(
            action=obj["action"],
            accepted=obj["accepted"],
            revision=obj["revision"],
            status=obj["status"],
            message=obj["message"],
            severity=obj["severity"],
            snapshot=snap,
            reason=obj.get("reason"),
        )
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class PluginsChangedEvent:
    revision: int
    view: str
    workspace_id: str | None
    authority_status: str
    row_count: int
    stale_cache: bool

    def validate(self) -> None:
        _validate_non_neg_int(self.revision)
        _validate_plugins_view(self.view)
        if self.workspace_id is not None:
            validate_plugins_identifier(
                self.workspace_id, err_code="invalid_plugins_workspace_id"
            )
        _validate_bounded_str(self.authority_status)
        _validate_non_neg_int(self.row_count, max_value=MAX_PLUGINS_ROWS)
        _validate_bool(self.stale_cache)

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "revision": self.revision,
            "view": self.view,
            "workspace_id": self.workspace_id,
            "authority_status": self.authority_status,
            "row_count": self.row_count,
            "stale_cache": self.stale_cache,
        }

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "plugins.changed",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_service_snapshot(cls, snap: PluginsViewSnapshot) -> PluginsChangedEvent:
        ws_wire_id = (
            _project_wire_id(snap.workspace_id, allow_empty=False)
            if snap.workspace_id is not None
            else None
        )
        parsed = cls(
            revision=snap.revision,
            view=snap.view,
            workspace_id=ws_wire_id,
            authority_status=_truncate_utf8(snap.authority_status),
            row_count=min(len(snap.rows), MAX_PLUGINS_ROWS),
            stale_cache=bool(snap.stale_cache),
        )
        parsed.validate()
        return parsed

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> PluginsChangedEvent:
        if message.message_type != "plugins.changed":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload,
            frozenset(
                {
                    "revision",
                    "view",
                    "workspace_id",
                    "authority_status",
                    "row_count",
                    "stale_cache",
                }
            ),
        )
        parsed = cls(
            revision=obj["revision"],
            view=obj["view"],
            workspace_id=obj["workspace_id"],
            authority_status=obj["authority_status"],
            row_count=obj["row_count"],
            stale_cache=obj["stale_cache"],
        )
        parsed.validate()
        return parsed


class PluginsProtocolHandler:
    """Async ``ControlMessage`` dispatcher backed strictly by ``PluginsViewService``."""

    def __init__(self, service: PluginsViewService) -> None:
        self._service = service
        self._wire_to_raw_id: dict[str, str] = {}

    @property
    def service(self) -> PluginsViewService:
        return self._service

    def _resolve_raw_id(self, wire_id: str | None) -> str | None:
        if not wire_id:
            return None
        return self._wire_to_raw_id.get(wire_id, wire_id)

    def _serialize_snapshot(
        self, snapshot: PluginsViewSnapshot
    ) -> PluginsSnapshotResponse:
        mapping: dict[str, str] = {}
        payload = PluginsSnapshotResponse.from_service_snapshot(
            snapshot, wire_to_raw_out=mapping
        )
        self._wire_to_raw_id.update(mapping)
        # Keep reverse map bounded if many pages/workspaces are visited in one session.
        if len(self._wire_to_raw_id) > 2048:
            self._wire_to_raw_id = mapping
        return payload

    def changed_event_from_snapshot(
        self, snapshot: PluginsViewSnapshot
    ) -> dict[str, Any]:
        return PluginsChangedEvent.from_service_snapshot(snapshot).to_payload()

    async def handle_message_async(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "plugins.snapshot.request":
            req = PluginsSnapshotRequest.from_control_message(message)
            snap = await self._service.snapshot(refresh=bool(req.refresh))
            return self._serialize_snapshot(snap).to_control_message(message.request_id)

        if message.message_type == "plugins.command.request":
            cmd = PluginsCommandRequest.from_control_message(message)
            if cmd.action == "set_view":
                assert cmd.view is not None
                result = await self._service.set_view(cmd.view)
            elif cmd.action == "set_query":
                assert cmd.query is not None
                result = await self._service.set_query(cmd.query)
            elif cmd.action == "set_page":
                assert cmd.page is not None
                result = await self._service.set_page(cmd.page)
            elif cmd.action == "select_item":
                result = await self._service.select_item(
                    self._resolve_raw_id(cmd.item_id)
                )
            elif cmd.action == "refresh_source":
                result = await self._service.refresh_selected_source(
                    self._resolve_raw_id(cmd.source_id)
                )
            elif cmd.action == "read_readme":
                result = await self._service.read_selected_readme(
                    self._resolve_raw_id(cmd.installation_id)
                )
            elif cmd.action == "refresh":
                result = await self._service.refresh()
            else:
                raise ControlProtocolError("invalid_plugins_action")
            mapping: dict[str, str] = {}
            resp = PluginsCommandResponse.from_command_result(
                result, wire_to_raw_out=mapping
            )
            self._wire_to_raw_id.update(mapping)
            if len(self._wire_to_raw_id) > 2048:
                self._wire_to_raw_id = mapping
            return resp.to_control_message(message.request_id)

        raise ControlProtocolError("unsupported_type")


def build_plugins_protocol_fixtures() -> dict[str, bytes]:
    """Build deterministic canonical JSON envelopes for Python↔Rust golden parity tests."""

    async def _build() -> dict[str, bytes]:
        installed_row = SimpleNamespace(
            installation_id="inst-review-001",
            alias="Code Review Helper",
            effective_active=True,
            override="workspace enabled",
            activation_default=True,
            trusted=True,
            selected_components=("skill.review",),
            ready_components=("skill.review",),
            revision_digest="sha256:rev001",
            dialect="chatbook-native",
            source_id="src-official",
            origin="https://plugins.example.test/review.git",
            ref="v1.2.0",
            commit="abc123def456",
            components=(
                SimpleNamespace(
                    component_id="skill.review",
                    support="supported",
                    evidence=(
                        SimpleNamespace(
                            level="verified",
                            observed_at="2026-12-30T08:00:00+00:00",
                        ),
                    ),
                    dependencies=(),
                    blockers=(),
                ),
            ),
        )
        source_row = SimpleNamespace(
            source_id="src-official",
            locator=SimpleNamespace(
                url="https://plugins.example.test/catalog.git",
                ref="main",
            ),
            catalog_path=".agents/plugins/marketplace.json",
            fetched_at="2026-12-30T08:05:00+00:00",
            cached=True,
            refresh_error=None,
        )

        async def _read_workspace() -> tuple[str | None, str]:
            return ("workspace-a", "Workspace Alpha")

        async def _read_installed(
            workspace_id: str | None, query: str, offset: int, limit: int
        ) -> tuple[Any, ...]:
            rows = (installed_row,)
            if query:
                rows = tuple(
                    r for r in rows if query.casefold() in r.alias.casefold()
                )
            return rows[offset : offset + limit]

        async def _read_readme(
            installation_id: str, revision_digest: str, workspace_id: str | None
        ) -> str:
            return "# Code Review Helper\nChecks diffs for common regressions."

        service = PluginsViewService(
            read_active_workspace=_read_workspace,
            read_installed=_read_installed,
            list_sources=lambda: (source_row,),
            read_readme=_read_readme,
            read_authority_status=lambda: "ready",
        )
        handler = PluginsProtocolHandler(service)

        snap_req = PluginsSnapshotRequest(refresh=True).to_control_message(
            "plugins-snap-1", FIXTURE_REQUEST_DEADLINE_MS
        )
        snap_resp = await handler.handle_message_async(snap_req)

        select_req = PluginsCommandRequest(
            action="select_item", item_id="inst-review-001"
        ).to_control_message("plugins-cmd-select-1", FIXTURE_REQUEST_DEADLINE_MS)
        select_resp = await handler.handle_message_async(select_req)

        readme_req = PluginsCommandRequest(
            action="read_readme", installation_id="inst-review-001"
        ).to_control_message("plugins-cmd-readme-1", FIXTURE_REQUEST_DEADLINE_MS)
        readme_resp = await handler.handle_message_async(readme_req)

        final_snap = await service.snapshot()
        changed_msg = PluginsChangedEvent.from_service_snapshot(
            final_snap
        ).to_control_message("plugins-chg-1")

        fixtures: dict[str, bytes] = {}
        for filename, msg in (
            ("plugins_snapshot_request.json", snap_req),
            ("plugins_snapshot_response.json", snap_resp),
            ("plugins_command_request.json", select_req),
            ("plugins_command_response.json", select_resp),
            ("plugins_command_readme_response.json", readme_resp),
            ("plugins_changed.json", changed_msg),
        ):
            # Validate canonical wire encoding via encode_control_frame, then format pretty UTF-8 JSON.
            wire_obj = json.loads(encode_control_frame(msg)[4:].decode("utf-8"))
            fixtures[filename] = (
                json.dumps(wire_obj, indent=2, sort_keys=True, ensure_ascii=False)
                + "\n"
            ).encode("utf-8")
        return fixtures

    return asyncio.run(_build())


def export_plugins_protocol_fixtures(target_dir: Any) -> list[str]:
    """Write deterministic golden Plugins protocol fixtures to ``target_dir``."""
    from pathlib import Path

    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for name, body in build_plugins_protocol_fixtures().items():
        path = out_dir / name
        path.write_bytes(body)
        written.append(str(path))
    return written


__all__ = [
    "FIXTURE_REQUEST_DEADLINE_MS",
    "MAX_PLUGINS_ACTIONS",
    "MAX_PLUGINS_DOCUMENT_BYTES",
    "MAX_PLUGINS_ID_CHARS",
    "MAX_PLUGINS_PAGE",
    "MAX_PLUGINS_QUERY_CHARS",
    "MAX_PLUGINS_REASON_CHARS",
    "MAX_PLUGINS_ROWS",
    "MAX_PLUGINS_TEXT_BYTES",
    "PLUGINS_PROTOCOL_SCHEMA_VERSION",
    "VALID_PLUGINS_ACTIONS",
    "VALID_PLUGINS_SEVERITIES",
    "VALID_PLUGINS_STATUSES",
    "PluginsActionPayload",
    "PluginsChangedEvent",
    "PluginsCommandRequest",
    "PluginsCommandResponse",
    "PluginsProtocolHandler",
    "PluginsRowPayload",
    "PluginsSnapshotRequest",
    "PluginsSnapshotResponse",
    "build_plugins_protocol_fixtures",
    "export_plugins_protocol_fixtures",
    "validate_plugins_identifier",
]
