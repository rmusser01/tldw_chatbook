"""Typed protocol surface and fixture exporter for the Kanban destination (ADR-385 Rule 5 Step 2).

Uses ``tldw_chatbook.Canvas.control_protocol`` v3 framing and envelopes directly
(ADR-385 Rule 4: zero second framing). Strictly Textual-free and app-free, with
typed Python decoders/validators mirroring ``shell-rs/src/kanban_protocol.rs`` 1:1.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
    encode_control_frame,
)
from tldw_chatbook.Kanban_Interop.board_models import (
    BoardCapabilities,
    BoardRef,
    BoardSnapshot,
    CardView,
    ChecklistItemView,
    FilterState,
)
from tldw_chatbook.Kanban_Interop.kanban_view_service import (
    VALID_KANBAN_DIRECTIONS_SET,
    VALID_KANBAN_ORIGINS_SET,
    VALID_KANBAN_SOURCE_KINDS_SET,
    KanbanCommandResult,
    KanbanViewService,
    KanbanViewSnapshot,
)

#: Version of the Kanban destination payload schema carried inside ControlMessage.
KANBAN_PROTOCOL_SCHEMA_VERSION = 1

#: Upper bound on Kanban board key lengths in Unicode scalar values (covers deep backlog_md paths).
MAX_KANBAN_BOARD_KEY_CHARS = 1024

#: Upper bound on Kanban wire identifier lengths (card_id, checklist_id, item_id, list_id, status).
MAX_KANBAN_ID_CHARS = 256

#: Upper bound on filter text length in Unicode scalar values.
MAX_KANBAN_QUERY_CHARS = 1024

#: Upper bound on command refusal reason length in Unicode scalar values.
MAX_KANBAN_REASON_CHARS = 128

#: Bounded collection ceilings enforced identically on Python and Rust sides.
MAX_KANBAN_BOARDS = 128
MAX_KANBAN_COLUMNS = 32
MAX_KANBAN_CARDS_PER_COLUMN = 500
MAX_KANBAN_TOTAL_CARDS = 2_000
MAX_KANBAN_COUNT = 1_000_000
MAX_KANBAN_CHECKLIST_ITEMS = 200
MAX_KANBAN_TAGS = 64
MAX_KANBAN_WARNINGS = 32
MAX_KANBAN_ACTIONS = 16

#: Per-string UTF-8 byte ceiling for short display strings.
MAX_KANBAN_TEXT_BYTES = 4096

#: Per-string UTF-8 byte ceiling for multi-line card description payloads.
MAX_KANBAN_DESCRIPTION_BYTES = 65_536

#: Deterministic positive epoch-ms deadline emitted in golden request fixtures.
FIXTURE_REQUEST_DEADLINE_MS = 1_900_000_007_000

#: Supported Kanban command action names.
VALID_KANBAN_ACTIONS: frozenset[str] = frozenset(
    {
        "refresh",
        "select_board",
        "apply_nav_context",
        "set_filter",
        "clear_filters",
        "select_card",
        "move_selection",
        "bootstrap_board",
        "create_card",
        "update_card",
        "move_card",
        "move_card_relative",
        "reorder_card",
        "toggle_checklist_item",
        "add_checklist_item",
        "archive_card",
        "delete_card",
    }
)

VALID_KANBAN_BOARD_SOURCE_KINDS: frozenset[str] = frozenset({"local", "backlog_md"})
VALID_KANBAN_SEVERITIES: frozenset[str] = frozenset({"information", "warning", "error"})
VALID_KANBAN_STATUSES: frozenset[str] = frozenset({"ok", "declined", "error"})

#: Allowed payload keys per Kanban command action (strict 1:1 parity with Rust).
_ALLOWED_COMMAND_KEYS: dict[str, frozenset[str]] = {
    "refresh": frozenset({"action"}),
    "select_board": frozenset({"action", "board_key"}),
    "apply_nav_context": frozenset({"action", "board_key", "column", "card_id"}),
    "set_filter": frozenset({"action", "text", "priority", "label"}),
    "clear_filters": frozenset({"action"}),
    "select_card": frozenset({"action", "card_id"}),
    "move_selection": frozenset({"action", "direction"}),
    "bootstrap_board": frozenset({"action"}),
    "create_card": frozenset(
        {
            "action",
            "title",
            "status",
            "description",
            "priority",
            "due_date",
            "labels",
            "assignees",
            "milestone",
        }
    ),
    "update_card": frozenset(
        {
            "action",
            "card_id",
            "title",
            "status",
            "description",
            "priority",
            "due_date",
            "labels",
            "assignees",
            "milestone",
            "clear_priority",
            "clear_due_date",
            "clear_milestone",
        }
    ),
    "move_card": frozenset({"action", "card_id", "target_status"}),
    "move_card_relative": frozenset({"action", "card_id", "delta"}),
    "reorder_card": frozenset({"action", "card_id", "delta"}),
    "toggle_checklist_item": frozenset(
        {"action", "card_id", "checklist_id", "item_id", "checked"}
    ),
    "add_checklist_item": frozenset({"action", "card_id", "text", "checklist_id"}),
    "archive_card": frozenset({"action", "card_id"}),
    "delete_card": frozenset({"action", "card_id"}),
}

_U64_MAX = (1 << 64) - 1


def _has_control_chars(value: str) -> bool:
    """Reject C0 (< 0x20), DEL (0x7F), and C1 (0x80..=0x9F) control characters."""
    return any(
        ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F for ch in value
    )


def _has_disallowed_multiline_control_chars(value: str) -> bool:
    """Allow \\t, \\n, \\r in multiline text; reject all other C0, DEL, and C1 controls."""
    for ch in value:
        code = ord(ch)
        if code in (0x09, 0x0A, 0x0D):
            continue
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            return True
    return False


def _truncate_utf8(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _sanitize_identifier(value: str, *, max_chars: int = MAX_KANBAN_ID_CHARS) -> str:
    cleaned = "".join(
        ch
        for ch in str(value)
        if not (ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F)
    )
    return cleaned[:max_chars]


def _sanitize_single_line(
    value: str, *, max_bytes: int = MAX_KANBAN_TEXT_BYTES
) -> str:
    out: list[str] = []
    for ch in str(value):
        code = ord(ch)
        if code in (0x09, 0x0A, 0x0D):
            out.append(" ")
        elif code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            continue
        else:
            out.append(ch)
    return _truncate_utf8("".join(out), max_bytes)


def _sanitize_multiline(
    value: str, *, max_bytes: int = MAX_KANBAN_DESCRIPTION_BYTES
) -> str:
    out: list[str] = []
    for ch in str(value):
        code = ord(ch)
        if code in (0x09, 0x0A, 0x0D):
            out.append(ch)
        elif code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            continue
        else:
            out.append(ch)
    return _truncate_utf8("".join(out), max_bytes)


def _validate_identifier(
    value: Any,
    *,
    allow_empty: bool = False,
    max_chars: int = MAX_KANBAN_ID_CHARS,
    err_code: str = "invalid_payload_field",
) -> str:
    if not isinstance(value, str):
        raise ControlProtocolError(err_code)
    if not value:
        if allow_empty:
            return value
        raise ControlProtocolError(err_code)
    if len(value) > max_chars or _has_control_chars(value):
        raise ControlProtocolError(err_code)
    return value


def _validate_bounded_text(
    value: Any,
    *,
    max_bytes: int = MAX_KANBAN_TEXT_BYTES,
    allow_multiline: bool = False,
    err_code: str = "invalid_payload_field",
) -> str:
    if not isinstance(value, str):
        raise ControlProtocolError(err_code)
    if len(value.encode("utf-8")) > max_bytes:
        raise ControlProtocolError(err_code)
    if allow_multiline:
        if _has_disallowed_multiline_control_chars(value):
            raise ControlProtocolError(err_code)
    elif _has_control_chars(value):
        raise ControlProtocolError(err_code)
    return value


def _validate_query(value: Any) -> str:
    if not isinstance(value, str):
        raise ControlProtocolError("invalid_kanban_filter")
    if len(value) > MAX_KANBAN_QUERY_CHARS or _has_control_chars(value):
        raise ControlProtocolError("invalid_kanban_filter")
    return value


def _validate_non_negative_int(
    value: Any, *, max_value: int = _U64_MAX, err_code: str = "invalid_payload_field"
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ControlProtocolError(err_code)
    if value < 0 or value > max_value:
        raise ControlProtocolError(err_code)
    return value


def _validate_bool(value: Any, *, err_code: str = "invalid_payload_field") -> bool:
    if not isinstance(value, bool):
        raise ControlProtocolError(err_code)
    return value


def _validate_string_list(
    value: Any,
    *,
    max_items: int = MAX_KANBAN_TAGS,
    max_bytes: int = MAX_KANBAN_TEXT_BYTES,
    err_code: str = "invalid_payload_field",
) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ControlProtocolError(err_code)
    return tuple(
        _validate_bounded_text(item, max_bytes=max_bytes, err_code=err_code)
        for item in value
    )


def _require_exact_keys(
    mapping: Any,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    *,
    err_code: str = "invalid_payload_field",
) -> Mapping[str, Any]:
    if not isinstance(mapping, Mapping):
        raise ControlProtocolError(err_code)
    keys = set(mapping.keys())
    if not required.issubset(keys):
        raise ControlProtocolError("missing_payload_field")
    if not keys.issubset(required | optional):
        raise ControlProtocolError("unknown_payload_field")
    return mapping


# -- payload dataclasses ------------------------------------------------------


@dataclass(frozen=True)
class KanbanBoardPayload:
    board_key: str
    source_kind: str
    name: str
    read_only: bool
    origin: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_key": self.board_key,
            "source_kind": self.source_kind,
            "name": self.name,
            "read_only": self.read_only,
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> KanbanBoardPayload:
        data = _require_exact_keys(
            raw,
            frozenset({"board_key", "source_kind", "name", "read_only", "origin"}),
        )
        board_key = _validate_identifier(
            data["board_key"],
            max_chars=MAX_KANBAN_BOARD_KEY_CHARS,
            err_code="invalid_kanban_board_key",
        )
        source_kind = data["source_kind"]
        if (
            not isinstance(source_kind, str)
            or source_kind not in VALID_KANBAN_BOARD_SOURCE_KINDS
        ):
            raise ControlProtocolError("invalid_payload_field")
        origin = data["origin"]
        if not isinstance(origin, str) or origin not in VALID_KANBAN_ORIGINS_SET:
            raise ControlProtocolError("invalid_payload_field")
        return cls(
            board_key=board_key,
            source_kind=source_kind,
            name=_validate_bounded_text(data["name"]),
            read_only=_validate_bool(data["read_only"]),
            origin=origin,
        )


@dataclass(frozen=True)
class KanbanCapabilitiesPayload:
    can_manage_columns: bool
    can_edit_due_date: bool
    can_edit_assignees: bool
    can_edit_milestone: bool
    can_reorder_cards: bool
    can_delete_cards: bool
    can_add_checklist_items: bool
    read_only: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "can_manage_columns": self.can_manage_columns,
            "can_edit_due_date": self.can_edit_due_date,
            "can_edit_assignees": self.can_edit_assignees,
            "can_edit_milestone": self.can_edit_milestone,
            "can_reorder_cards": self.can_reorder_cards,
            "can_delete_cards": self.can_delete_cards,
            "can_add_checklist_items": self.can_add_checklist_items,
            "read_only": self.read_only,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> KanbanCapabilitiesPayload:
        data = _require_exact_keys(
            raw,
            frozenset(
                {
                    "can_manage_columns",
                    "can_edit_due_date",
                    "can_edit_assignees",
                    "can_edit_milestone",
                    "can_reorder_cards",
                    "can_delete_cards",
                    "can_add_checklist_items",
                    "read_only",
                }
            ),
        )
        return cls(
            can_manage_columns=_validate_bool(data["can_manage_columns"]),
            can_edit_due_date=_validate_bool(data["can_edit_due_date"]),
            can_edit_assignees=_validate_bool(data["can_edit_assignees"]),
            can_edit_milestone=_validate_bool(data["can_edit_milestone"]),
            can_reorder_cards=_validate_bool(data["can_reorder_cards"]),
            can_delete_cards=_validate_bool(data["can_delete_cards"]),
            can_add_checklist_items=_validate_bool(data["can_add_checklist_items"]),
            read_only=_validate_bool(data["read_only"]),
        )


@dataclass(frozen=True)
class KanbanChecklistItemPayload:
    checklist_id: str
    checklist_name: str
    item_id: str
    text: str
    checked: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "checklist_id": self.checklist_id,
            "checklist_name": self.checklist_name,
            "item_id": self.item_id,
            "text": self.text,
            "checked": self.checked,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> KanbanChecklistItemPayload:
        data = _require_exact_keys(
            raw,
            frozenset({"checklist_id", "checklist_name", "item_id", "text", "checked"}),
        )
        return cls(
            checklist_id=_validate_identifier(data["checklist_id"]),
            checklist_name=_validate_bounded_text(data["checklist_name"]),
            item_id=_validate_identifier(data["item_id"]),
            text=_validate_bounded_text(data["text"]),
            checked=_validate_bool(data["checked"]),
        )


@dataclass(frozen=True)
class KanbanCardSummaryPayload:
    card_id: str
    display_id: str
    title: str
    status: str
    priority: str
    due_date: str
    labels: tuple[str, ...]
    assignees: tuple[str, ...]
    milestone: str
    checklist_done: int
    checklist_total: int
    details_loaded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "display_id": self.display_id,
            "title": self.title,
            "status": self.status,
            "priority": self.priority,
            "due_date": self.due_date,
            "labels": list(self.labels),
            "assignees": list(self.assignees),
            "milestone": self.milestone,
            "checklist_done": self.checklist_done,
            "checklist_total": self.checklist_total,
            "details_loaded": self.details_loaded,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> KanbanCardSummaryPayload:
        data = _require_exact_keys(
            raw,
            frozenset(
                {
                    "card_id",
                    "display_id",
                    "title",
                    "status",
                    "priority",
                    "due_date",
                    "labels",
                    "assignees",
                    "milestone",
                    "checklist_done",
                    "checklist_total",
                    "details_loaded",
                }
            ),
        )
        done = _validate_non_negative_int(
            data["checklist_done"], max_value=MAX_KANBAN_CHECKLIST_ITEMS
        )
        total = _validate_non_negative_int(
            data["checklist_total"], max_value=MAX_KANBAN_CHECKLIST_ITEMS
        )
        if done > total:
            raise ControlProtocolError("invalid_payload_field")
        return cls(
            card_id=_validate_identifier(
                data["card_id"], err_code="invalid_kanban_card_id"
            ),
            display_id=_validate_bounded_text(data["display_id"]),
            title=_validate_bounded_text(data["title"]),
            status=_validate_identifier(data["status"]),
            priority=_validate_bounded_text(data["priority"]),
            due_date=_validate_bounded_text(data["due_date"]),
            labels=_validate_string_list(data["labels"]),
            assignees=_validate_string_list(data["assignees"]),
            milestone=_validate_bounded_text(data["milestone"]),
            checklist_done=done,
            checklist_total=total,
            details_loaded=_validate_bool(data["details_loaded"]),
        )


@dataclass(frozen=True)
class KanbanCardDetailPayload:
    card_id: str
    display_id: str
    title: str
    status: str
    description: str
    priority: str
    due_date: str
    labels: tuple[str, ...]
    assignees: tuple[str, ...]
    milestone: str
    checklist_done: int
    checklist_total: int
    checklists: tuple[KanbanChecklistItemPayload, ...]
    updated_at: str
    details_loaded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "display_id": self.display_id,
            "title": self.title,
            "status": self.status,
            "description": self.description,
            "priority": self.priority,
            "due_date": self.due_date,
            "labels": list(self.labels),
            "assignees": list(self.assignees),
            "milestone": self.milestone,
            "checklist_done": self.checklist_done,
            "checklist_total": self.checklist_total,
            "checklists": [item.to_dict() for item in self.checklists],
            "updated_at": self.updated_at,
            "details_loaded": self.details_loaded,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> KanbanCardDetailPayload:
        data = _require_exact_keys(
            raw,
            frozenset(
                {
                    "card_id",
                    "display_id",
                    "title",
                    "status",
                    "description",
                    "priority",
                    "due_date",
                    "labels",
                    "assignees",
                    "milestone",
                    "checklist_done",
                    "checklist_total",
                    "checklists",
                    "updated_at",
                    "details_loaded",
                }
            ),
        )
        done = _validate_non_negative_int(
            data["checklist_done"], max_value=MAX_KANBAN_CHECKLIST_ITEMS
        )
        total = _validate_non_negative_int(
            data["checklist_total"], max_value=MAX_KANBAN_CHECKLIST_ITEMS
        )
        if done > total:
            raise ControlProtocolError("invalid_payload_field")
        raw_checklists = data["checklists"]
        if (
            not isinstance(raw_checklists, list)
            or len(raw_checklists) > MAX_KANBAN_CHECKLIST_ITEMS
        ):
            raise ControlProtocolError("invalid_payload_field")
        checklists = tuple(
            KanbanChecklistItemPayload.from_dict(item) for item in raw_checklists
        )
        return cls(
            card_id=_validate_identifier(
                data["card_id"], err_code="invalid_kanban_card_id"
            ),
            display_id=_validate_bounded_text(data["display_id"]),
            title=_validate_bounded_text(data["title"]),
            status=_validate_identifier(data["status"]),
            description=_validate_bounded_text(
                data["description"],
                max_bytes=MAX_KANBAN_DESCRIPTION_BYTES,
                allow_multiline=True,
            ),
            priority=_validate_bounded_text(data["priority"]),
            due_date=_validate_bounded_text(data["due_date"]),
            labels=_validate_string_list(data["labels"]),
            assignees=_validate_string_list(data["assignees"]),
            milestone=_validate_bounded_text(data["milestone"]),
            checklist_done=done,
            checklist_total=total,
            checklists=checklists,
            updated_at=_validate_bounded_text(data["updated_at"]),
            details_loaded=_validate_bool(data["details_loaded"]),
        )


@dataclass(frozen=True)
class KanbanColumnPayload:
    status: str
    list_id: str
    total_count: int
    visible_count: int
    cards: tuple[KanbanCardSummaryPayload, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "list_id": self.list_id,
            "total_count": self.total_count,
            "visible_count": self.visible_count,
            "cards": [card.to_dict() for card in self.cards],
        }

    @classmethod
    def from_dict(cls, raw: Any) -> KanbanColumnPayload:
        data = _require_exact_keys(
            raw,
            frozenset({"status", "list_id", "total_count", "visible_count", "cards"}),
        )
        raw_cards = data["cards"]
        if not isinstance(raw_cards, list) or len(raw_cards) > MAX_KANBAN_CARDS_PER_COLUMN:
            raise ControlProtocolError("invalid_payload_field")
        cards = tuple(KanbanCardSummaryPayload.from_dict(item) for item in raw_cards)
        visible_count = _validate_non_negative_int(
            data["visible_count"], max_value=MAX_KANBAN_CARDS_PER_COLUMN
        )
        total_count = _validate_non_negative_int(
            data["total_count"], max_value=MAX_KANBAN_COUNT
        )
        if visible_count != len(cards) or total_count < visible_count:
            raise ControlProtocolError("invalid_payload_field")
        status = _validate_identifier(data["status"])
        for card in cards:
            if card.status != status:
                raise ControlProtocolError("invalid_payload_field")
        return cls(
            status=status,
            list_id=_validate_identifier(data["list_id"], allow_empty=True),
            total_count=total_count,
            visible_count=visible_count,
            cards=cards,
        )


@dataclass(frozen=True)
class KanbanActionPayload:
    action_id: str
    label: str
    enabled: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "label": self.label,
            "enabled": self.enabled,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> KanbanActionPayload:
        data = _require_exact_keys(
            raw, frozenset({"action_id", "label", "enabled", "reason"})
        )
        return cls(
            action_id=_validate_identifier(data["action_id"]),
            label=_validate_bounded_text(data["label"]),
            enabled=_validate_bool(data["enabled"]),
            reason=_validate_bounded_text(data["reason"]),
        )


@dataclass(frozen=True)
class KanbanSnapshotRequest:
    refresh: bool | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.refresh is not None:
            payload["refresh"] = self.refresh
        return payload

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "kanban.snapshot.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> KanbanSnapshotRequest:
        if message.message_type != "kanban.snapshot.request":
            raise ControlProtocolError("unexpected_message_type")
        data = _require_exact_keys(
            message.payload, frozenset(), frozenset({"refresh"})
        )
        refresh = None
        if "refresh" in data:
            refresh = _validate_bool(data["refresh"])
        return cls(refresh=refresh)


@dataclass(frozen=True)
class KanbanSnapshotResponse:
    schema_version: int
    revision: int
    boards: tuple[KanbanBoardPayload, ...]
    active_board_key: str
    board_name: str
    source_kind: str
    has_board: bool
    capabilities: KanbanCapabilitiesPayload
    filter_text: str
    filter_priority: str
    filter_label: str
    available_priorities: tuple[str, ...]
    available_labels: tuple[str, ...]
    status_line: str
    parse_warnings: tuple[str, ...]
    columns: tuple[KanbanColumnPayload, ...]
    selected_column: str
    selected_card_id: str
    selected_card: KanbanCardDetailPayload | None
    actions: tuple[KanbanActionPayload, ...]

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "boards": [board.to_dict() for board in self.boards],
            "active_board_key": self.active_board_key,
            "board_name": self.board_name,
            "source_kind": self.source_kind,
            "has_board": self.has_board,
            "capabilities": self.capabilities.to_dict(),
            "filter_text": self.filter_text,
            "filter_priority": self.filter_priority,
            "filter_label": self.filter_label,
            "available_priorities": list(self.available_priorities),
            "available_labels": list(self.available_labels),
            "status_line": self.status_line,
            "parse_warnings": list(self.parse_warnings),
            "columns": [column.to_dict() for column in self.columns],
            "selected_column": self.selected_column,
            "selected_card_id": self.selected_card_id,
            "actions": [action.to_dict() for action in self.actions],
        }
        if self.selected_card is not None:
            payload["selected_card"] = self.selected_card.to_dict()
        return payload

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "kanban.snapshot.response",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_view_snapshot(cls, snap: KanbanViewSnapshot) -> KanbanSnapshotResponse:
        # Cap boards while preserving active_board_key if present beyond cap.
        active_board_key = (
            _sanitize_identifier(
                snap.active_board_key, max_chars=MAX_KANBAN_BOARD_KEY_CHARS
            )
            if snap.has_board
            else ""
        )
        projected_boards: list[KanbanBoardPayload] = []
        seen_board_keys: set[str] = set()
        for b in snap.boards:
            bkey = _sanitize_identifier(
                b.board_key, max_chars=MAX_KANBAN_BOARD_KEY_CHARS
            )
            if not bkey or bkey in seen_board_keys:
                continue
            seen_board_keys.add(bkey)
            projected_boards.append(
                KanbanBoardPayload(
                    board_key=bkey,
                    source_kind=(
                        b.source_kind
                        if b.source_kind in VALID_KANBAN_BOARD_SOURCE_KINDS
                        else "local"
                    ),
                    name=_sanitize_single_line(b.name),
                    read_only=bool(b.read_only),
                    origin=(
                        b.origin if b.origin in VALID_KANBAN_ORIGINS_SET else "local_db"
                    ),
                )
            )
        if len(projected_boards) > MAX_KANBAN_BOARDS:
            capped_boards = projected_boards[:MAX_KANBAN_BOARDS]
            if active_board_key and not any(
                b.board_key == active_board_key for b in capped_boards
            ):
                active_match = next(
                    (b for b in projected_boards if b.board_key == active_board_key),
                    None,
                )
                if active_match is not None:
                    capped_boards[-1] = active_match
            projected_boards = capped_boards

        raw_selected_col = _sanitize_identifier(snap.selected_column)
        raw_selected_id = _sanitize_identifier(snap.selected_card_id)

        projected_columns: list[KanbanColumnPayload] = []
        card_status_by_id: dict[str, str] = {}
        seen_statuses: set[str] = set()

        if snap.has_board:
            # Cap columns while preserving selected_column if present beyond cap.
            candidate_cols = []
            for col in snap.columns:
                st = _sanitize_identifier(col.status)
                if not st or st in seen_statuses:
                    continue
                seen_statuses.add(st)
                candidate_cols.append((st, col))
            if len(candidate_cols) > MAX_KANBAN_COLUMNS:
                capped_cols = candidate_cols[:MAX_KANBAN_COLUMNS]
                if raw_selected_col and not any(
                    st == raw_selected_col for st, _ in capped_cols
                ):
                    match = next(
                        (
                            pair
                            for pair in candidate_cols
                            if pair[0] == raw_selected_col
                        ),
                        None,
                    )
                    if match is not None:
                        capped_cols[-1] = match
                candidate_cols = capped_cols

            # Allocate total card budget evenly while guaranteeing selected card fits.
            remaining_total = MAX_KANBAN_TOTAL_CARDS
            col_count = len(candidate_cols)
            for idx, (col_status, col) in enumerate(candidate_cols):
                cols_left = max(1, col_count - idx)
                fair_share = max(1, remaining_total // cols_left)
                col_budget = min(
                    MAX_KANBAN_CARDS_PER_COLUMN,
                    remaining_total,
                    max(fair_share, min(len(col.cards), MAX_KANBAN_CARDS_PER_COLUMN)),
                )
                # Leave at least 1 slot for later columns that might hold selected_card_id.
                if (
                    raw_selected_id
                    and raw_selected_col != col_status
                    and remaining_total > 1
                    and idx + 1 < col_count
                ):
                    col_budget = min(col_budget, remaining_total - 1)

                col_cards: list[KanbanCardSummaryPayload] = []
                selected_summary: KanbanCardSummaryPayload | None = None
                for c in col.cards:
                    cid = _sanitize_identifier(c.card_id)
                    if not cid or cid in card_status_by_id:
                        continue
                    c_total = min(max(0, int(c.checklist_total)), MAX_KANBAN_CHECKLIST_ITEMS)
                    c_done = min(max(0, int(c.checklist_done)), c_total)
                    summary = KanbanCardSummaryPayload(
                        card_id=cid,
                        display_id=_sanitize_single_line(c.display_id),
                        title=_sanitize_single_line(c.title),
                        status=col_status,
                        priority=_sanitize_single_line(c.priority),
                        due_date=_sanitize_single_line(c.due_date),
                        labels=tuple(
                            _sanitize_single_line(x) for x in c.labels[:MAX_KANBAN_TAGS]
                        ),
                        assignees=tuple(
                            _sanitize_single_line(x)
                            for x in c.assignees[:MAX_KANBAN_TAGS]
                        ),
                        milestone=_sanitize_single_line(c.milestone),
                        checklist_done=c_done,
                        checklist_total=c_total,
                        details_loaded=bool(c.details_loaded),
                    )
                    if cid == raw_selected_id:
                        selected_summary = summary
                    if len(col_cards) < col_budget:
                        col_cards.append(summary)
                        card_status_by_id[cid] = col_status

                if (
                    selected_summary is not None
                    and selected_summary.card_id not in card_status_by_id
                    and col_budget > 0
                ):
                    if col_cards:
                        dropped = col_cards.pop()
                        card_status_by_id.pop(dropped.card_id, None)
                    col_cards.append(selected_summary)
                    card_status_by_id[selected_summary.card_id] = col_status

                remaining_total = max(0, remaining_total - len(col_cards))
                vis_count = len(col_cards)
                tot_count = min(
                    max(vis_count, int(col.total_count)), MAX_KANBAN_COUNT
                )
                projected_columns.append(
                    KanbanColumnPayload(
                        status=col_status,
                        list_id=_sanitize_identifier(col.list_id),
                        total_count=tot_count,
                        visible_count=vis_count,
                        cards=tuple(col_cards),
                    )
                )

        final_statuses = {c.status for c in projected_columns}
        selected_card_id = ""
        selected_card: KanbanCardDetailPayload | None = None
        selected_column = (
            raw_selected_col if raw_selected_col in final_statuses else ""
        )
        if (
            snap.has_board
            and raw_selected_id
            and raw_selected_id in card_status_by_id
            and snap.selected_card is not None
        ):
            owner_col = card_status_by_id[raw_selected_id]
            selected_card_id = raw_selected_id
            selected_column = owner_col
            sc = snap.selected_card
            cl_items = tuple(
                KanbanChecklistItemPayload(
                    checklist_id=_sanitize_identifier(i.checklist_id) or "cl",
                    checklist_name=_sanitize_single_line(i.checklist_name),
                    item_id=_sanitize_identifier(i.item_id) or "item",
                    text=_sanitize_single_line(i.text),
                    checked=bool(i.checked),
                )
                for i in sc.checklists[:MAX_KANBAN_CHECKLIST_ITEMS]
            )
            sc_total = min(
                max(0, int(sc.checklist_total)), MAX_KANBAN_CHECKLIST_ITEMS
            )
            sc_done = min(max(0, int(sc.checklist_done)), sc_total)
            selected_card = KanbanCardDetailPayload(
                card_id=selected_card_id,
                display_id=_sanitize_single_line(sc.display_id),
                title=_sanitize_single_line(sc.title),
                status=owner_col,
                description=_sanitize_multiline(sc.description),
                priority=_sanitize_single_line(sc.priority),
                due_date=_sanitize_single_line(sc.due_date),
                labels=tuple(
                    _sanitize_single_line(x) for x in sc.labels[:MAX_KANBAN_TAGS]
                ),
                assignees=tuple(
                    _sanitize_single_line(x) for x in sc.assignees[:MAX_KANBAN_TAGS]
                ),
                milestone=_sanitize_single_line(sc.milestone),
                checklist_done=sc_done,
                checklist_total=sc_total,
                checklists=cl_items,
                updated_at=_sanitize_single_line(sc.updated_at),
                details_loaded=bool(sc.details_loaded),
            )

        source_kind = (
            snap.source_kind
            if snap.has_board and snap.source_kind in VALID_KANBAN_BOARD_SOURCE_KINDS
            else ("local" if snap.has_board else "none")
        )
        response = cls(
            schema_version=KANBAN_PROTOCOL_SCHEMA_VERSION,
            revision=max(0, int(snap.revision)),
            boards=tuple(projected_boards),
            active_board_key=active_board_key,
            board_name=_sanitize_single_line(snap.board_name),
            source_kind=source_kind,
            has_board=bool(snap.has_board),
            capabilities=KanbanCapabilitiesPayload(
                can_manage_columns=bool(snap.capabilities.can_manage_columns),
                can_edit_due_date=bool(snap.capabilities.can_edit_due_date),
                can_edit_assignees=bool(snap.capabilities.can_edit_assignees),
                can_edit_milestone=bool(snap.capabilities.can_edit_milestone),
                can_reorder_cards=bool(snap.capabilities.can_reorder_cards),
                can_delete_cards=bool(snap.capabilities.can_delete_cards),
                can_add_checklist_items=bool(snap.capabilities.can_add_checklist_items),
                read_only=bool(snap.capabilities.read_only),
            ),
            filter_text=_sanitize_identifier(
                snap.filter_text, max_chars=MAX_KANBAN_QUERY_CHARS
            ),
            filter_priority=_sanitize_single_line(snap.filter_priority),
            filter_label=_sanitize_single_line(snap.filter_label),
            available_priorities=tuple(
                _sanitize_single_line(x)
                for x in snap.available_priorities[:MAX_KANBAN_TAGS]
            ),
            available_labels=tuple(
                _sanitize_single_line(x)
                for x in snap.available_labels[:MAX_KANBAN_TAGS]
            ),
            status_line=_sanitize_single_line(snap.status_line),
            parse_warnings=tuple(
                _sanitize_single_line(x)
                for x in snap.parse_warnings[:MAX_KANBAN_WARNINGS]
            ),
            columns=tuple(projected_columns),
            selected_column=selected_column,
            selected_card_id=selected_card_id,
            selected_card=selected_card,
            actions=tuple(
                KanbanActionPayload(
                    action_id=_sanitize_identifier(a.action_id) or "action",
                    label=_sanitize_single_line(a.label),
                    enabled=bool(a.enabled),
                    reason=_sanitize_single_line(a.reason),
                )
                for a in snap.actions[:MAX_KANBAN_ACTIONS]
            ),
        )
        # Self-validate projected wire response before emitting.
        return cls.from_payload(response.to_payload())

    @classmethod
    def from_payload(cls, raw: Any) -> KanbanSnapshotResponse:
        data = _require_exact_keys(
            raw,
            frozenset(
                {
                    "schema_version",
                    "revision",
                    "boards",
                    "active_board_key",
                    "board_name",
                    "source_kind",
                    "has_board",
                    "capabilities",
                    "filter_text",
                    "filter_priority",
                    "filter_label",
                    "available_priorities",
                    "available_labels",
                    "status_line",
                    "parse_warnings",
                    "columns",
                    "selected_column",
                    "selected_card_id",
                    "actions",
                }
            ),
            frozenset({"selected_card"}),
        )
        schema_version = _validate_non_negative_int(data["schema_version"])
        if schema_version != KANBAN_PROTOCOL_SCHEMA_VERSION:
            raise ControlProtocolError("unsupported_schema_version")
        revision = _validate_non_negative_int(data["revision"])

        raw_boards = data["boards"]
        if not isinstance(raw_boards, list) or len(raw_boards) > MAX_KANBAN_BOARDS:
            raise ControlProtocolError("invalid_payload_field")
        boards = tuple(KanbanBoardPayload.from_dict(item) for item in raw_boards)

        active_board_key = _validate_identifier(
            data["active_board_key"],
            allow_empty=True,
            max_chars=MAX_KANBAN_BOARD_KEY_CHARS,
            err_code="invalid_kanban_board_key",
        )
        board_name = _validate_bounded_text(data["board_name"])
        source_kind = data["source_kind"]
        if (
            not isinstance(source_kind, str)
            or source_kind not in VALID_KANBAN_SOURCE_KINDS_SET
        ):
            raise ControlProtocolError("invalid_payload_field")
        has_board = _validate_bool(data["has_board"])
        if not has_board and (source_kind != "none" or active_board_key):
            raise ControlProtocolError("invalid_payload_field")
        if has_board and source_kind == "none":
            raise ControlProtocolError("invalid_payload_field")

        capabilities = KanbanCapabilitiesPayload.from_dict(data["capabilities"])
        filter_text = _validate_query(data["filter_text"])
        filter_priority = _validate_bounded_text(data["filter_priority"])
        filter_label = _validate_bounded_text(data["filter_label"])
        available_priorities = _validate_string_list(data["available_priorities"])
        available_labels = _validate_string_list(data["available_labels"])
        status_line = _validate_bounded_text(data["status_line"])
        parse_warnings = _validate_string_list(
            data["parse_warnings"], max_items=MAX_KANBAN_WARNINGS
        )

        raw_columns = data["columns"]
        if not isinstance(raw_columns, list) or len(raw_columns) > MAX_KANBAN_COLUMNS:
            raise ControlProtocolError("invalid_payload_field")
        columns = tuple(KanbanColumnPayload.from_dict(item) for item in raw_columns)
        if not has_board and columns:
            raise ControlProtocolError("invalid_payload_field")
        seen_statuses: set[str] = set()
        card_status_by_id: dict[str, str] = {}
        total_cards = 0
        for col in columns:
            if col.status in seen_statuses:
                raise ControlProtocolError("invalid_payload_field")
            seen_statuses.add(col.status)
            for card in col.cards:
                if card.card_id in card_status_by_id:
                    raise ControlProtocolError("invalid_payload_field")
                card_status_by_id[card.card_id] = col.status
            total_cards += len(col.cards)
        if total_cards > MAX_KANBAN_TOTAL_CARDS:
            raise ControlProtocolError("invalid_payload_field")

        selected_column = _validate_identifier(data["selected_column"], allow_empty=True)
        if selected_column and selected_column not in seen_statuses:
            raise ControlProtocolError("invalid_payload_field")

        selected_card_id = _validate_identifier(
            data["selected_card_id"],
            allow_empty=True,
            err_code="invalid_kanban_card_id",
        )
        raw_selected_card = data.get("selected_card")
        selected_card = (
            KanbanCardDetailPayload.from_dict(raw_selected_card)
            if raw_selected_card is not None
            else None
        )
        if not selected_card_id:
            if selected_card is not None:
                raise ControlProtocolError("invalid_payload_field")
        else:
            owner_col = card_status_by_id.get(selected_card_id)
            if owner_col is None or selected_column != owner_col:
                raise ControlProtocolError("invalid_payload_field")
            if (
                selected_card is None
                or selected_card.card_id != selected_card_id
                or selected_card.status != owner_col
            ):
                raise ControlProtocolError("invalid_payload_field")
        if not has_board and (
            selected_column or selected_card_id or selected_card is not None
        ):
            raise ControlProtocolError("invalid_payload_field")

        raw_actions = data["actions"]
        if not isinstance(raw_actions, list) or len(raw_actions) > MAX_KANBAN_ACTIONS:
            raise ControlProtocolError("invalid_payload_field")
        actions = tuple(KanbanActionPayload.from_dict(item) for item in raw_actions)

        return cls(
            schema_version=schema_version,
            revision=revision,
            boards=boards,
            active_board_key=active_board_key,
            board_name=board_name,
            source_kind=source_kind,
            has_board=has_board,
            capabilities=capabilities,
            filter_text=filter_text,
            filter_priority=filter_priority,
            filter_label=filter_label,
            available_priorities=available_priorities,
            available_labels=available_labels,
            status_line=status_line,
            parse_warnings=parse_warnings,
            columns=columns,
            selected_column=selected_column,
            selected_card_id=selected_card_id,
            selected_card=selected_card,
            actions=actions,
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> KanbanSnapshotResponse:
        if message.message_type != "kanban.snapshot.response":
            raise ControlProtocolError("unexpected_message_type")
        return cls.from_payload(message.payload)


@dataclass(frozen=True)
class KanbanCommandRequest:
    action: str
    board_key: str | None = None
    column: str | None = None
    card_id: str | None = None
    text: str | None = None
    priority: str | None = None
    label: str | None = None
    direction: str | None = None
    title: str | None = None
    status: str | None = None
    description: str | None = None
    due_date: str | None = None
    labels: tuple[str, ...] | None = None
    assignees: tuple[str, ...] | None = None
    milestone: str | None = None
    clear_priority: bool | None = None
    clear_due_date: bool | None = None
    clear_milestone: bool | None = None
    target_status: str | None = None
    delta: int | None = None
    checklist_id: str | None = None
    item_id: str | None = None
    checked: bool | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": self.action}
        optional_fields: tuple[tuple[str, Any], ...] = (
            ("board_key", self.board_key),
            ("column", self.column),
            ("card_id", self.card_id),
            ("text", self.text),
            ("priority", self.priority),
            ("label", self.label),
            ("direction", self.direction),
            ("title", self.title),
            ("status", self.status),
            ("description", self.description),
            ("due_date", self.due_date),
            ("labels", list(self.labels) if self.labels is not None else None),
            ("assignees", list(self.assignees) if self.assignees is not None else None),
            ("milestone", self.milestone),
            ("clear_priority", self.clear_priority),
            ("clear_due_date", self.clear_due_date),
            ("clear_milestone", self.clear_milestone),
            ("target_status", self.target_status),
            ("delta", self.delta),
            ("checklist_id", self.checklist_id),
            ("item_id", self.item_id),
            ("checked", self.checked),
        )
        for key, value in optional_fields:
            if value is not None:
                payload[key] = value
        return payload

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "kanban.command.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> KanbanCommandRequest:
        if message.message_type != "kanban.command.request":
            raise ControlProtocolError("unexpected_message_type")
        payload = message.payload
        if not isinstance(payload, Mapping):
            raise ControlProtocolError("invalid_payload_field")
        action = payload.get("action")
        if not isinstance(action, str) or action not in VALID_KANBAN_ACTIONS:
            raise ControlProtocolError("invalid_kanban_action")
        allowed = _ALLOWED_COMMAND_KEYS[action]
        if not set(payload.keys()).issubset(allowed):
            raise ControlProtocolError("unknown_payload_field")
        if any(value is None for value in payload.values()):
            raise ControlProtocolError("invalid_payload_field")

        if action in ("refresh", "clear_filters", "bootstrap_board"):
            return cls(action=action)

        if action == "select_board":
            if "board_key" not in payload:
                raise ControlProtocolError("invalid_kanban_board_key")
            return cls(
                action=action,
                board_key=_validate_identifier(
                    payload["board_key"],
                    max_chars=MAX_KANBAN_BOARD_KEY_CHARS,
                    err_code="invalid_kanban_board_key",
                ),
            )

        if action == "apply_nav_context":
            board_key = (
                _validate_identifier(
                    payload["board_key"],
                    allow_empty=True,
                    max_chars=MAX_KANBAN_BOARD_KEY_CHARS,
                    err_code="invalid_kanban_board_key",
                )
                if "board_key" in payload
                else None
            )
            column = (
                _validate_identifier(payload["column"], allow_empty=True)
                if "column" in payload
                else None
            )
            card_id = (
                _validate_identifier(
                    payload["card_id"],
                    allow_empty=True,
                    err_code="invalid_kanban_card_id",
                )
                if "card_id" in payload
                else None
            )
            return cls(
                action=action, board_key=board_key, column=column, card_id=card_id
            )

        if action == "set_filter":
            text = _validate_query(payload["text"]) if "text" in payload else None
            priority = (
                _validate_bounded_text(
                    payload["priority"], err_code="invalid_kanban_filter"
                )
                if "priority" in payload
                else None
            )
            label = (
                _validate_bounded_text(
                    payload["label"], err_code="invalid_kanban_filter"
                )
                if "label" in payload
                else None
            )
            return cls(action=action, text=text, priority=priority, label=label)

        if action in ("select_card", "archive_card", "delete_card"):
            if "card_id" not in payload:
                raise ControlProtocolError("invalid_kanban_card_id")
            return cls(
                action=action,
                card_id=_validate_identifier(
                    payload["card_id"], err_code="invalid_kanban_card_id"
                ),
            )

        if action == "move_selection":
            direction = payload.get("direction")
            if (
                not isinstance(direction, str)
                or direction not in VALID_KANBAN_DIRECTIONS_SET
            ):
                raise ControlProtocolError("invalid_kanban_direction")
            return cls(action=action, direction=direction)

        if action == "create_card":
            if "title" not in payload:
                raise ControlProtocolError("invalid_payload_field")
            title = _validate_bounded_text(payload["title"])
            if not title.strip():
                raise ControlProtocolError("invalid_payload_field")
            return cls(
                action=action,
                title=title,
                status=(
                    _validate_identifier(payload["status"], allow_empty=True)
                    if "status" in payload
                    else None
                ),
                description=(
                    _validate_bounded_text(
                        payload["description"],
                        max_bytes=MAX_KANBAN_DESCRIPTION_BYTES,
                        allow_multiline=True,
                    )
                    if "description" in payload
                    else None
                ),
                priority=(
                    _validate_bounded_text(payload["priority"])
                    if "priority" in payload
                    else None
                ),
                due_date=(
                    _validate_bounded_text(payload["due_date"])
                    if "due_date" in payload
                    else None
                ),
                labels=(
                    _validate_string_list(payload["labels"])
                    if "labels" in payload
                    else None
                ),
                assignees=(
                    _validate_string_list(payload["assignees"])
                    if "assignees" in payload
                    else None
                ),
                milestone=(
                    _validate_bounded_text(payload["milestone"])
                    if "milestone" in payload
                    else None
                ),
            )

        if action == "update_card":
            if "card_id" not in payload:
                raise ControlProtocolError("invalid_kanban_card_id")
            card_id = _validate_identifier(
                payload["card_id"], err_code="invalid_kanban_card_id"
            )
            title = None
            if "title" in payload:
                title = _validate_bounded_text(payload["title"])
                if not title.strip():
                    raise ControlProtocolError("invalid_payload_field")
            return cls(
                action=action,
                card_id=card_id,
                title=title,
                status=(
                    _validate_identifier(payload["status"])
                    if "status" in payload
                    else None
                ),
                description=(
                    _validate_bounded_text(
                        payload["description"],
                        max_bytes=MAX_KANBAN_DESCRIPTION_BYTES,
                        allow_multiline=True,
                    )
                    if "description" in payload
                    else None
                ),
                priority=(
                    _validate_bounded_text(payload["priority"])
                    if "priority" in payload
                    else None
                ),
                due_date=(
                    _validate_bounded_text(payload["due_date"])
                    if "due_date" in payload
                    else None
                ),
                labels=(
                    _validate_string_list(payload["labels"])
                    if "labels" in payload
                    else None
                ),
                assignees=(
                    _validate_string_list(payload["assignees"])
                    if "assignees" in payload
                    else None
                ),
                milestone=(
                    _validate_bounded_text(payload["milestone"])
                    if "milestone" in payload
                    else None
                ),
                clear_priority=(
                    _validate_bool(payload["clear_priority"])
                    if "clear_priority" in payload
                    else None
                ),
                clear_due_date=(
                    _validate_bool(payload["clear_due_date"])
                    if "clear_due_date" in payload
                    else None
                ),
                clear_milestone=(
                    _validate_bool(payload["clear_milestone"])
                    if "clear_milestone" in payload
                    else None
                ),
            )

        if action == "move_card":
            if "card_id" not in payload or "target_status" not in payload:
                raise ControlProtocolError("invalid_payload_field")
            return cls(
                action=action,
                card_id=_validate_identifier(
                    payload["card_id"], err_code="invalid_kanban_card_id"
                ),
                target_status=_validate_identifier(payload["target_status"]),
            )

        if action in ("move_card_relative", "reorder_card"):
            if "card_id" not in payload or "delta" not in payload:
                raise ControlProtocolError("invalid_payload_field")
            raw_delta = payload["delta"]
            if (
                isinstance(raw_delta, bool)
                or not isinstance(raw_delta, int)
                or raw_delta not in (-1, 1)
            ):
                raise ControlProtocolError("invalid_kanban_delta")
            return cls(
                action=action,
                card_id=_validate_identifier(
                    payload["card_id"], err_code="invalid_kanban_card_id"
                ),
                delta=raw_delta,
            )

        if action == "toggle_checklist_item":
            for key in ("card_id", "checklist_id", "item_id", "checked"):
                if key not in payload:
                    raise ControlProtocolError("invalid_payload_field")
            return cls(
                action=action,
                card_id=_validate_identifier(
                    payload["card_id"], err_code="invalid_kanban_card_id"
                ),
                checklist_id=_validate_identifier(payload["checklist_id"]),
                item_id=_validate_identifier(payload["item_id"]),
                checked=_validate_bool(payload["checked"]),
            )

        # add_checklist_item
        if "card_id" not in payload or "text" not in payload:
            raise ControlProtocolError("invalid_payload_field")
        text = _validate_bounded_text(payload["text"])
        if not text.strip():
            raise ControlProtocolError("invalid_payload_field")
        checklist_id = (
            _validate_identifier(payload["checklist_id"], allow_empty=True)
            if "checklist_id" in payload
            else None
        )
        return cls(
            action=action,
            card_id=_validate_identifier(
                payload["card_id"], err_code="invalid_kanban_card_id"
            ),
            text=text,
            checklist_id=checklist_id,
        )


@dataclass(frozen=True)
class KanbanCommandResponse:
    action: str
    accepted: bool
    revision: int
    status: str
    message: str
    severity: str
    snapshot: KanbanSnapshotResponse | None = None
    reason: str | None = None

    def to_payload(self) -> dict[str, Any]:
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
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "kanban.command.response",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_command_result(cls, result: KanbanCommandResult) -> KanbanCommandResponse:
        clean_reason = (
            _sanitize_identifier(result.reason, max_chars=MAX_KANBAN_REASON_CHARS)
            if result.reason
            else ""
        )
        if not result.accepted and not clean_reason:
            clean_reason = "command_declined"
        resp = cls(
            action=result.action,
            accepted=bool(result.accepted),
            revision=max(0, int(result.revision)),
            status=result.status,
            message=_sanitize_single_line(result.message),
            severity=result.severity,
            snapshot=(
                KanbanSnapshotResponse.from_view_snapshot(result.snapshot)
                if result.snapshot is not None
                else None
            ),
            reason=clean_reason or None,
        )
        return cls.from_control_message(resp.to_control_message("validate"))

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> KanbanCommandResponse:
        if message.message_type != "kanban.command.response":
            raise ControlProtocolError("unexpected_message_type")
        data = _require_exact_keys(
            message.payload,
            frozenset(
                {"action", "accepted", "revision", "status", "message", "severity"}
            ),
            frozenset({"snapshot", "reason"}),
        )
        action = data["action"]
        if not isinstance(action, str) or action not in VALID_KANBAN_ACTIONS:
            raise ControlProtocolError("invalid_kanban_action")
        accepted = _validate_bool(data["accepted"])
        revision = _validate_non_negative_int(data["revision"])
        status = data["status"]
        if not isinstance(status, str) or status not in VALID_KANBAN_STATUSES:
            raise ControlProtocolError("invalid_payload_field")
        if accepted and status != "ok":
            raise ControlProtocolError("invalid_payload_field")
        if not accepted and status == "ok":
            raise ControlProtocolError("invalid_payload_field")
        severity = data["severity"]
        if not isinstance(severity, str) or severity not in VALID_KANBAN_SEVERITIES:
            raise ControlProtocolError("invalid_payload_field")
        msg = _validate_bounded_text(data["message"])

        snapshot = None
        if "snapshot" in data and data["snapshot"] is not None:
            snapshot = KanbanSnapshotResponse.from_payload(data["snapshot"])
            if snapshot.revision != revision:
                raise ControlProtocolError("invalid_payload_field")

        reason = None
        if "reason" in data and data["reason"] is not None:
            reason = _validate_identifier(
                data["reason"], max_chars=MAX_KANBAN_REASON_CHARS
            )
        if not accepted and not reason:
            raise ControlProtocolError("invalid_payload_field")

        return cls(
            action=action,
            accepted=accepted,
            revision=revision,
            status=status,
            message=msg,
            severity=severity,
            snapshot=snapshot,
            reason=reason,
        )


@dataclass(frozen=True)
class KanbanChangedEvent:
    revision: int
    active_board_key: str
    board_count: int
    column_count: int
    visible_card_count: int
    read_only: bool

    def to_payload(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "active_board_key": self.active_board_key,
            "board_count": self.board_count,
            "column_count": self.column_count,
            "visible_card_count": self.visible_card_count,
            "read_only": self.read_only,
        }

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "kanban.changed",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> KanbanChangedEvent:
        if message.message_type != "kanban.changed":
            raise ControlProtocolError("unexpected_message_type")
        data = _require_exact_keys(
            message.payload,
            frozenset(
                {
                    "revision",
                    "active_board_key",
                    "board_count",
                    "column_count",
                    "visible_card_count",
                    "read_only",
                }
            ),
        )
        return cls(
            revision=_validate_non_negative_int(data["revision"]),
            active_board_key=_validate_identifier(
                data["active_board_key"],
                allow_empty=True,
                max_chars=MAX_KANBAN_BOARD_KEY_CHARS,
                err_code="invalid_kanban_board_key",
            ),
            board_count=_validate_non_negative_int(
                data["board_count"], max_value=MAX_KANBAN_BOARDS
            ),
            column_count=_validate_non_negative_int(
                data["column_count"], max_value=MAX_KANBAN_COLUMNS
            ),
            visible_card_count=_validate_non_negative_int(
                data["visible_card_count"], max_value=MAX_KANBAN_COUNT
            ),
            read_only=_validate_bool(data["read_only"]),
        )


# -- host RPC dispatcher ------------------------------------------------------


class KanbanProtocolHostHandler:
    """Async RPC handler wiring ``kanban.*`` ControlMessages to ``KanbanViewService``."""

    def __init__(self, service: KanbanViewService) -> None:
        self._service = service

    @property
    def service(self) -> KanbanViewService:
        return self._service

    def changed_event_from_snapshot(
        self, snapshot: KanbanViewSnapshot
    ) -> dict[str, Any]:
        """Build and validate a content-free ``kanban.changed`` payload."""
        raw = self._service.changed_event_payload(snapshot)
        evt = KanbanChangedEvent.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "kanban.changed",
                "kanban-validate",
                None,
                raw,
            )
        )
        return evt.to_payload()

    async def handle_message(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "kanban.snapshot.request":
            req = KanbanSnapshotRequest.from_control_message(message)
            snap = await self._service.snapshot(refresh=bool(req.refresh))
            return KanbanSnapshotResponse.from_view_snapshot(snap).to_control_message(
                message.request_id
            )

        if message.message_type == "kanban.command.request":
            req = KanbanCommandRequest.from_control_message(message)
            result = await self._dispatch_command(req)
            return KanbanCommandResponse.from_command_result(result).to_control_message(
                message.request_id
            )

        raise ControlProtocolError("unsupported_request_type")

    async def _dispatch_command(
        self, req: KanbanCommandRequest
    ) -> KanbanCommandResult:
        action = req.action
        if action == "refresh":
            return await self._service.refresh()
        if action == "select_board":
            assert req.board_key is not None
            return await self._service.select_board(req.board_key)
        if action == "apply_nav_context":
            return await self._service.apply_nav_context(
                board_key=req.board_key or "",
                column=req.column or "",
                card_id=req.card_id or "",
            )
        if action == "set_filter":
            return await self._service.set_filter(
                text=req.text,
                priority=req.priority,
                label=req.label,
            )
        if action == "clear_filters":
            return await self._service.clear_filters()
        if action == "select_card":
            assert req.card_id is not None
            return await self._service.select_card(req.card_id)
        if action == "move_selection":
            assert req.direction is not None
            return await self._service.move_selection(req.direction)
        if action == "bootstrap_board":
            return await self._service.bootstrap_board()
        if action == "create_card":
            assert req.title is not None
            return await self._service.create_card(
                title=req.title,
                status=req.status,
                description=req.description or "",
                priority=req.priority,
                due_date=req.due_date,
                labels=req.labels or (),
                assignees=req.assignees or (),
                milestone=req.milestone,
            )
        if action == "update_card":
            assert req.card_id is not None
            return await self._service.update_card(
                req.card_id,
                title=req.title,
                status=req.status,
                description=req.description,
                priority=req.priority,
                due_date=req.due_date,
                labels=req.labels,
                assignees=req.assignees,
                milestone=req.milestone,
                clear_priority=bool(req.clear_priority),
                clear_due_date=bool(req.clear_due_date),
                clear_milestone=bool(req.clear_milestone),
            )
        if action == "move_card":
            assert req.card_id is not None and req.target_status is not None
            return await self._service.move_card(req.card_id, req.target_status)
        if action == "move_card_relative":
            assert req.card_id is not None and req.delta is not None
            return await self._service.move_card_relative(req.card_id, req.delta)
        if action == "reorder_card":
            assert req.card_id is not None and req.delta is not None
            return await self._service.reorder_card(req.card_id, req.delta)
        if action == "toggle_checklist_item":
            assert (
                req.card_id is not None
                and req.checklist_id is not None
                and req.item_id is not None
                and req.checked is not None
            )
            return await self._service.toggle_checklist_item(
                req.card_id, req.checklist_id, req.item_id, req.checked
            )
        if action == "add_checklist_item":
            assert req.card_id is not None and req.text is not None
            return await self._service.add_checklist_item(
                req.card_id, req.text, checklist_id=req.checklist_id
            )
        if action == "archive_card":
            assert req.card_id is not None
            return await self._service.archive_card(req.card_id)
        if action == "delete_card":
            assert req.card_id is not None
            return await self._service.delete_card(req.card_id)
        raise ControlProtocolError("invalid_kanban_action")


# -- deterministic golden fixtures --------------------------------------------


def _message_to_fixture_dict(message: ControlMessage) -> dict[str, Any]:
    """Serialize a ``ControlMessage`` to the exact JSON dict verified by Rust & Python."""
    frame = encode_control_frame(message)
    body = frame[4:]
    return json.loads(body.decode("utf-8"))


def build_kanban_protocol_fixtures() -> dict[str, dict[str, Any]]:
    """Build the deterministic golden ``kanban.*`` protocol fixture suite."""
    personal_ref = BoardRef(
        board_key="local:1",
        source_kind="local",
        name="Personal",
        read_only=False,
        origin="local_db",
    )
    backlog_ref = BoardRef(
        board_key="backlog_md:/projects/chatbook",
        source_kind="backlog_md",
        name="Chatbook Backlog",
        read_only=True,
        origin="workspace",
    )

    card_1 = CardView(
        id="101",
        list_id=10,
        title="Ship Ratatui Kanban board",
        status="Doing",
        description="Build pure view-models, v3 protocol, and keyboard-first Ratatui board.\nIncludes checklist support.",
        priority="high",
        due_date="2026-12-31",
        labels=("architecture", "ratatui"),
        assignees=("@dev",),
        milestone="v0.9",
        checklists=(
            ChecklistItemView(
                checklist_id="cl-1",
                checklist_name="Acceptance Criteria",
                item_id="item-1",
                text="Extract app-free KanbanViewService",
                checked=True,
            ),
            ChecklistItemView(
                checklist_id="cl-1",
                checklist_name="Acceptance Criteria",
                item_id="item-2",
                text="Export shared v3 fixtures",
                checked=False,
            ),
        ),
        checklist_done=1,
        checklist_total=2,
        position=0.0,
        updated_at="2026-12-30T18:00:00Z",
        details_loaded=True,
    )
    card_2 = CardView(
        id="102",
        list_id=11,
        title="Audit keyboard navigation at 80x24",
        status="To Do",
        description="Verify h/l/j/k and Shift+H/L/K/J.",
        priority="medium",
        labels=("ux",),
        checklist_done=0,
        checklist_total=0,
        position=0.0,
        updated_at="2026-12-30T17:45:00Z",
        details_loaded=True,
    )
    card_3 = CardView(
        id="103",
        list_id=12,
        title="Ship Plugins Ratatui destination",
        status="Done",
        description="PR #4664 verified with Neon R2.",
        priority="low",
        labels=("ratatui",),
        checklist_done=2,
        checklist_total=2,
        position=0.0,
        updated_at="2026-12-30T17:30:00Z",
        details_loaded=True,
    )

    domain_snap = BoardSnapshot(
        board_id=1,
        board_name="Personal",
        statuses=("To Do", "Doing", "Done"),
        columns={
            "To Do": (card_2,),
            "Doing": (card_1,),
            "Done": (card_3,),
        },
        list_ids={"To Do": 11, "Doing": 10, "Done": 12},
        board_ref=personal_ref,
        column_ids={"To Do": "11", "Doing": "10", "Done": "12"},
        available_labels=("architecture", "ratatui", "ux"),
        available_priorities=("low", "medium", "high", "urgent"),
        capabilities=BoardCapabilities.local_default(),
        parse_warnings=(),
    )

    service = KanbanViewService()
    service._apply_loaded_snapshot_locked(
        (personal_ref, backlog_ref),
        domain_snap,
        reselect_card_id="101",
    )
    service._revision = 2
    populated_snap = service._project_snapshot_locked()

    service._filter_state = FilterState(text="ratatui", priority="high")
    service._apply_loaded_snapshot_locked(
        (personal_ref, backlog_ref),
        domain_snap,
        reselect_card_id="101",
    )
    service._revision = 3
    filtered_snap = service._project_snapshot_locked()

    snap_req = KanbanSnapshotRequest(refresh=True).to_control_message(
        "kanban-snap-1", FIXTURE_REQUEST_DEADLINE_MS
    )
    snap_resp = KanbanSnapshotResponse.from_view_snapshot(
        populated_snap
    ).to_control_message("kanban-snap-1")

    cmd_req = KanbanCommandRequest(
        action="move_card_relative", card_id="101", delta=1
    ).to_control_message("kanban-cmd-1", FIXTURE_REQUEST_DEADLINE_MS)
    cmd_resp_ok = KanbanCommandResponse(
        action="move_card_relative",
        accepted=True,
        revision=populated_snap.revision,
        status="ok",
        message="Moved #101 to Done.",
        severity="information",
        snapshot=KanbanSnapshotResponse.from_view_snapshot(populated_snap),
    ).to_control_message("kanban-cmd-1")

    cmd_resp_declined = KanbanCommandResponse(
        action="delete_card",
        accepted=False,
        revision=filtered_snap.revision,
        status="declined",
        message="Board Chatbook Backlog is read-only.",
        severity="warning",
        snapshot=KanbanSnapshotResponse.from_view_snapshot(filtered_snap),
        reason="board_read_only",
    ).to_control_message("kanban-cmd-2")

    changed_evt = KanbanChangedEvent(
        revision=filtered_snap.revision,
        active_board_key=filtered_snap.active_board_key,
        board_count=len(filtered_snap.boards),
        column_count=len(filtered_snap.columns),
        visible_card_count=sum(c.visible_count for c in filtered_snap.columns),
        read_only=filtered_snap.capabilities.read_only,
    ).to_control_message("kanban-evt-1")

    return {
        "kanban_snapshot_request.json": _message_to_fixture_dict(snap_req),
        "kanban_snapshot_response.json": _message_to_fixture_dict(snap_resp),
        "kanban_command_request_move.json": _message_to_fixture_dict(cmd_req),
        "kanban_command_response_ok.json": _message_to_fixture_dict(cmd_resp_ok),
        "kanban_command_response_declined.json": _message_to_fixture_dict(
            cmd_resp_declined
        ),
        "kanban_changed.json": _message_to_fixture_dict(changed_evt),
    }


def kanban_fixtures_digest(fixtures: Mapping[str, Mapping[str, Any]]) -> str:
    """Stable SHA-256 digest across sorted fixture payloads."""
    canonical = json.dumps(fixtures, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical).hexdigest()


__all__ = [
    "FIXTURE_REQUEST_DEADLINE_MS",
    "KANBAN_PROTOCOL_SCHEMA_VERSION",
    "MAX_KANBAN_ACTIONS",
    "MAX_KANBAN_BOARDS",
    "MAX_KANBAN_BOARD_KEY_CHARS",
    "MAX_KANBAN_CARDS_PER_COLUMN",
    "MAX_KANBAN_CHECKLIST_ITEMS",
    "MAX_KANBAN_COLUMNS",
    "MAX_KANBAN_COUNT",
    "MAX_KANBAN_DESCRIPTION_BYTES",
    "MAX_KANBAN_ID_CHARS",
    "MAX_KANBAN_QUERY_CHARS",
    "MAX_KANBAN_REASON_CHARS",
    "MAX_KANBAN_TAGS",
    "MAX_KANBAN_TEXT_BYTES",
    "MAX_KANBAN_TOTAL_CARDS",
    "MAX_KANBAN_WARNINGS",
    "VALID_KANBAN_ACTIONS",
    "VALID_KANBAN_BOARD_SOURCE_KINDS",
    "VALID_KANBAN_SEVERITIES",
    "VALID_KANBAN_STATUSES",
    "KanbanActionPayload",
    "KanbanBoardPayload",
    "KanbanCapabilitiesPayload",
    "KanbanCardDetailPayload",
    "KanbanCardSummaryPayload",
    "KanbanChangedEvent",
    "KanbanChecklistItemPayload",
    "KanbanColumnPayload",
    "KanbanCommandRequest",
    "KanbanCommandResponse",
    "KanbanProtocolHostHandler",
    "KanbanSnapshotRequest",
    "KanbanSnapshotResponse",
    "build_kanban_protocol_fixtures",
    "kanban_fixtures_digest",
]
