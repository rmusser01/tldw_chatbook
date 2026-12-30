"""Typed protocol surface and fixture exporter for the Home destination (ADR-385 Rule 5 Step 2).

Uses ``tldw_chatbook.Canvas.control_protocol`` v3 framing and envelopes directly
(ADR-385 Rule 4: zero second framing). Strictly Textual-free and app-free, with
typed Python decoders/validators mirroring ``shell-rs/src/home_protocol.rs`` 1:1.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
    encode_control_frame,
)
from tldw_chatbook.Home.dashboard_state import (
    HOME_RESUME_KIND_CONVERSATION,
    HomeActiveWorkItem,
    HomeDashboardInput,
)
from tldw_chatbook.Home.home_view_service import (
    HomeNavigationIntent,
    HomeViewService,
    HomeViewSnapshot,
)

#: Version of the Home destination payload schema carried inside ControlMessage.
HOME_PROTOCOL_SCHEMA_VERSION = 1

#: Upper bound on Home wire identifier lengths in Unicode scalar values.
MAX_HOME_ID_CHARS = 128

#: Upper bound on Home error/refusal reason length in Unicode scalar values.
MAX_HOME_REASON_CHARS = 128

#: Bounded per-section row ceiling so huge profiles never trip frame/collection limits.
MAX_HOME_SECTION_ROWS = 200

#: Bounded display collection ceilings across the Home wire boundary.
MAX_HOME_DETAILS_LINES = 64
MAX_HOME_CANVAS_LINES = 128
MAX_HOME_CANVAS_ACTIONS = 32

#: Per-string UTF-8 byte ceiling for display strings in Home snapshots.
MAX_HOME_TEXT_BYTES = 4096

#: Deterministic positive epoch-ms deadline emitted in golden request fixtures.
FIXTURE_REQUEST_DEADLINE_MS = 1_900_000_005_000

#: Valid triage rail section ids carried in ``rail_sections`` (details live in ``details_lines``).
VALID_HOME_RAIL_SECTION_IDS: tuple[str, ...] = ("attention", "running", "recent")

#: Valid preference section ids accepted by ``set_rail_section`` / ``toggle_rail_section``.
VALID_HOME_PREF_SECTION_IDS: tuple[str, ...] = (
    "attention",
    "running",
    "recent",
    "details",
)

#: Supported Home command action names.
VALID_HOME_ACTIONS: frozenset[str] = frozenset(
    {
        "select_row",
        "set_rail_section",
        "toggle_rail_section",
        "activate_primary",
        "activate_control",
        "refresh",
    }
)

#: Allowed payload keys per Home command action (strict per-action schema parity with Rust).
_ALLOWED_COMMAND_KEYS: dict[str, frozenset[str]] = {
    "select_row": frozenset({"action", "row_id"}),
    "set_rail_section": frozenset({"action", "section_id", "open", "persist"}),
    "toggle_rail_section": frozenset({"action", "section_id", "persist"}),
    "activate_primary": frozenset({"action"}),
    "activate_control": frozenset({"action", "control_id"}),
    "refresh": frozenset({"action"}),
}

_U64_MAX = (1 << 64) - 1


def _has_control_chars(value: str) -> bool:
    """Reject C0 (< 0x20), DEL (0x7F), and C1 (0x80..=0x9F) control characters."""
    return any(
        ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F for ch in value
    )


def validate_home_identifier(value: Any, *, err_code: str) -> str:
    """Validate a bounded, control-free Home wire identifier."""
    if (
        not isinstance(value, str)
        or not (1 <= len(value) <= MAX_HOME_ID_CHARS)
        or _has_control_chars(value)
    ):
        raise ControlProtocolError(err_code)
    return value


def _validate_home_reason(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not (1 <= len(value) <= MAX_HOME_REASON_CHARS)
        or _has_control_chars(value)
    ):
        raise ControlProtocolError("invalid_payload_field")
    return value


def _validate_bounded_str(value: Any, *, max_bytes: int = MAX_HOME_TEXT_BYTES) -> str:
    if not isinstance(value, str) or len(value.encode("utf-8")) > max_bytes:
        raise ControlProtocolError("invalid_payload_field")
    return value


def _truncate_utf8(value: str, *, max_bytes: int = MAX_HOME_TEXT_BYTES) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    ellipsis = "…"
    ellipsis_bytes = len(ellipsis.encode("utf-8"))
    budget = max(max_bytes - ellipsis_bytes, 0)
    cut = encoded[:budget].decode("utf-8", errors="ignore")
    return cut + ellipsis if budget > 0 else ""


def _validate_non_neg_int(value: Any, *, max_value: int = _U64_MAX) -> int:
    if (
        type(value) is not int
        or value < 0
        or value > max_value
    ):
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


def _project_wire_id(raw_id: str) -> str:
    """Return ``raw_id`` unchanged when wire-safe, or a deterministic bounded hash id."""
    if 1 <= len(raw_id) <= MAX_HOME_ID_CHARS and not _has_control_chars(raw_id):
        return raw_id
    digest = hashlib.sha256(raw_id.encode("utf-8", errors="surrogatepass")).hexdigest()[
        :24
    ]
    return f"hid:{digest}"


@dataclass(frozen=True, slots=True)
class HomeRailPreferencesPayload:
    attention_open: bool
    running_open: bool
    recent_open: bool
    details_open: bool

    def to_payload(self) -> dict[str, bool]:
        return {
            "attention_open": self.attention_open,
            "running_open": self.running_open,
            "recent_open": self.recent_open,
            "details_open": self.details_open,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "HomeRailPreferencesPayload":
        obj = _validate_exact_keys(
            payload,
            frozenset({"attention_open", "running_open", "recent_open", "details_open"}),
        )
        for key in ("attention_open", "running_open", "recent_open", "details_open"):
            if type(obj[key]) is not bool:
                raise ControlProtocolError("invalid_payload_field")
        return cls(
            attention_open=obj["attention_open"],
            running_open=obj["running_open"],
            recent_open=obj["recent_open"],
            details_open=obj["details_open"],
        )


@dataclass(frozen=True, slots=True)
class HomeRailRowPayload:
    row_id: str
    section_id: str
    glyph: str
    title: str
    age_label: str
    source: str
    status_category: str
    detail_route: str

    def to_payload(self) -> dict[str, str]:
        return {
            "row_id": self.row_id,
            "section_id": self.section_id,
            "glyph": self.glyph,
            "title": self.title,
            "age_label": self.age_label,
            "source": self.source,
            "status_category": self.status_category,
            "detail_route": self.detail_route,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "HomeRailRowPayload":
        obj = _validate_exact_keys(
            payload,
            frozenset(
                {
                    "row_id",
                    "section_id",
                    "glyph",
                    "title",
                    "age_label",
                    "source",
                    "status_category",
                    "detail_route",
                }
            ),
        )
        row_id = validate_home_identifier(obj["row_id"], err_code="invalid_home_row_id")
        section_id = obj["section_id"]
        if not isinstance(section_id, str) or section_id not in VALID_HOME_RAIL_SECTION_IDS:
            raise ControlProtocolError("invalid_home_section_id")
        return cls(
            row_id=row_id,
            section_id=section_id,
            glyph=_validate_bounded_str(obj["glyph"]),
            title=_validate_bounded_str(obj["title"]),
            age_label=_validate_bounded_str(obj["age_label"]),
            source=_validate_bounded_str(obj["source"]),
            status_category=_validate_bounded_str(obj["status_category"]),
            detail_route=_validate_bounded_str(obj["detail_route"]),
        )


@dataclass(frozen=True, slots=True)
class HomeRailSectionPayload:
    section_id: str
    title: str
    count: int
    empty_copy: str
    rows: tuple[HomeRailRowPayload, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "title": self.title,
            "count": self.count,
            "empty_copy": self.empty_copy,
            "rows": [row.to_payload() for row in self.rows],
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "HomeRailSectionPayload":
        obj = _validate_exact_keys(
            payload,
            frozenset({"section_id", "title", "count", "empty_copy", "rows"}),
        )
        section_id = obj["section_id"]
        if not isinstance(section_id, str) or section_id not in VALID_HOME_RAIL_SECTION_IDS:
            raise ControlProtocolError("invalid_home_section_id")
        count = _validate_non_neg_int(obj["count"])
        raw_rows = obj["rows"]
        if not isinstance(raw_rows, list) or len(raw_rows) > MAX_HOME_SECTION_ROWS:
            raise ControlProtocolError("invalid_payload_field")
        rows = tuple(HomeRailRowPayload.from_payload(item) for item in raw_rows)
        if count != len(rows):
            raise ControlProtocolError("invalid_payload_field")
        for row in rows:
            if row.section_id != section_id:
                raise ControlProtocolError("invalid_home_section_id")
        return cls(
            section_id=section_id,
            title=_validate_bounded_str(obj["title"]),
            count=count,
            empty_copy=_validate_bounded_str(obj["empty_copy"]),
            rows=rows,
        )


@dataclass(frozen=True, slots=True)
class HomeActionPayload:
    action_id: str
    label: str
    target_route: str
    reason: str

    def to_payload(self) -> dict[str, str]:
        return {
            "action_id": self.action_id,
            "label": self.label,
            "target_route": self.target_route,
            "reason": self.reason,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "HomeActionPayload":
        obj = _validate_exact_keys(
            payload,
            frozenset({"action_id", "label", "target_route", "reason"}),
        )
        return cls(
            action_id=_validate_bounded_str(obj["action_id"]),
            label=_validate_bounded_str(obj["label"]),
            target_route=_validate_bounded_str(obj["target_route"]),
            reason=_validate_bounded_str(obj["reason"]),
        )


@dataclass(frozen=True, slots=True)
class HomeControlPayload:
    control_id: str
    label: str
    target_route: str
    applies_to: str
    target_id: str | None

    def to_payload(self) -> dict[str, Any]:
        return {
            "control_id": self.control_id,
            "label": self.label,
            "target_route": self.target_route,
            "applies_to": self.applies_to,
            "target_id": self.target_id,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "HomeControlPayload":
        obj = _validate_exact_keys(
            payload,
            frozenset({"control_id", "label", "target_route", "applies_to", "target_id"}),
        )
        control_id = validate_home_identifier(
            obj["control_id"], err_code="invalid_home_control_id"
        )
        target_id = obj["target_id"]
        if target_id is not None:
            target_id = _validate_bounded_str(target_id)
        return cls(
            control_id=control_id,
            label=_validate_bounded_str(obj["label"]),
            target_route=_validate_bounded_str(obj["target_route"]),
            applies_to=_validate_bounded_str(obj["applies_to"]),
            target_id=target_id,
        )


@dataclass(frozen=True, slots=True)
class HomeCanvasPayload:
    title: str
    lines: tuple[str, ...]
    primary_control_id: str
    next_action_is_canvas: bool
    next_action: HomeActionPayload
    actions: tuple[HomeControlPayload, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "lines": list(self.lines),
            "primary_control_id": self.primary_control_id,
            "next_action_is_canvas": self.next_action_is_canvas,
            "next_action": self.next_action.to_payload(),
            "actions": [ctrl.to_payload() for ctrl in self.actions],
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "HomeCanvasPayload":
        obj = _validate_exact_keys(
            payload,
            frozenset(
                {
                    "title",
                    "lines",
                    "primary_control_id",
                    "next_action_is_canvas",
                    "next_action",
                    "actions",
                }
            ),
        )
        raw_lines = obj["lines"]
        if not isinstance(raw_lines, list) or len(raw_lines) > MAX_HOME_CANVAS_LINES:
            raise ControlProtocolError("invalid_payload_field")
        lines = tuple(_validate_bounded_str(line) for line in raw_lines)
        primary_control_id = obj["primary_control_id"]
        if not isinstance(primary_control_id, str):
            raise ControlProtocolError("invalid_payload_field")
        if primary_control_id:
            validate_home_identifier(
                primary_control_id, err_code="invalid_home_control_id"
            )
        if type(obj["next_action_is_canvas"]) is not bool:
            raise ControlProtocolError("invalid_payload_field")
        raw_actions = obj["actions"]
        if not isinstance(raw_actions, list) or len(raw_actions) > MAX_HOME_CANVAS_ACTIONS:
            raise ControlProtocolError("invalid_payload_field")
        actions = tuple(HomeControlPayload.from_payload(item) for item in raw_actions)
        return cls(
            title=_validate_bounded_str(obj["title"]),
            lines=lines,
            primary_control_id=primary_control_id,
            next_action_is_canvas=obj["next_action_is_canvas"],
            next_action=HomeActionPayload.from_payload(obj["next_action"]),
            actions=actions,
        )


@dataclass(frozen=True, slots=True)
class HomeNavigationPayload:
    target_route: str
    screen_context: Mapping[str, Any]

    def __post_init__(self) -> None:
        validate_home_identifier(self.target_route, err_code="invalid_payload_field")
        if not isinstance(self.screen_context, Mapping):
            raise ControlProtocolError("invalid_payload_field")
        if not isinstance(self.screen_context, MappingProxyType):
            object.__setattr__(
                self, "screen_context", MappingProxyType(dict(self.screen_context))
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "target_route": self.target_route,
            "screen_context": dict(self.screen_context),
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "HomeNavigationPayload":
        obj = _validate_exact_keys(
            payload, frozenset({"target_route", "screen_context"})
        )
        return cls(
            target_route=obj["target_route"],
            screen_context=obj["screen_context"],
        )


@dataclass(frozen=True, slots=True)
class HomeSnapshotRequest:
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
            "home.snapshot.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> "HomeSnapshotRequest":
        if message.message_type != "home.snapshot.request":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(message.payload, frozenset(), frozenset({"refresh"}))
        return cls(refresh=obj.get("refresh"))


@dataclass(frozen=True, slots=True)
class HomeSnapshotResponse:
    schema_version: int
    revision: int
    header_line: str
    selected_row_id: str
    rail_preferences: HomeRailPreferencesPayload
    rail_sections: tuple[HomeRailSectionPayload, ...]
    details_lines: tuple[str, ...]
    canvas: HomeCanvasPayload
    pending_approvals: int
    active_work_count: int

    def validate(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != HOME_PROTOCOL_SCHEMA_VERSION:
            raise ControlProtocolError("unsupported_home_schema_version")
        _validate_non_neg_int(self.revision)
        _validate_non_neg_int(self.pending_approvals)
        _validate_non_neg_int(self.active_work_count)
        if len(self.details_lines) > MAX_HOME_DETAILS_LINES:
            raise ControlProtocolError("invalid_payload_field")
        seen_sections: set[str] = set()
        seen_rows: set[str] = set()
        for section in self.rail_sections:
            if section.section_id in seen_sections:
                raise ControlProtocolError("invalid_home_section_id")
            seen_sections.add(section.section_id)
            if section.count != len(section.rows):
                raise ControlProtocolError("invalid_payload_field")
            for row in section.rows:
                if row.section_id != section.section_id:
                    raise ControlProtocolError("invalid_home_section_id")
                validate_home_identifier(row.row_id, err_code="invalid_home_row_id")
                if row.row_id in seen_rows:
                    raise ControlProtocolError("invalid_home_row_id")
                seen_rows.add(row.row_id)
        if self.selected_row_id:
            validate_home_identifier(
                self.selected_row_id, err_code="invalid_home_row_id"
            )
            if self.selected_row_id not in seen_rows:
                raise ControlProtocolError("invalid_home_row_id")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "header_line": self.header_line,
            "selected_row_id": self.selected_row_id,
            "rail_preferences": self.rail_preferences.to_payload(),
            "rail_sections": [sec.to_payload() for sec in self.rail_sections],
            "details_lines": list(self.details_lines),
            "canvas": self.canvas.to_payload(),
            "pending_approvals": self.pending_approvals,
            "active_work_count": self.active_work_count,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "HomeSnapshotResponse":
        obj = _validate_exact_keys(
            payload,
            frozenset(
                {
                    "schema_version",
                    "revision",
                    "header_line",
                    "selected_row_id",
                    "rail_preferences",
                    "rail_sections",
                    "details_lines",
                    "canvas",
                    "pending_approvals",
                    "active_work_count",
                }
            ),
        )
        schema_version = obj["schema_version"]
        if type(schema_version) is not int or schema_version < 0:
            raise ControlProtocolError("invalid_payload_field")
        if schema_version != HOME_PROTOCOL_SCHEMA_VERSION:
            raise ControlProtocolError("unsupported_home_schema_version")
        raw_sections = obj["rail_sections"]
        if not isinstance(raw_sections, list):
            raise ControlProtocolError("invalid_payload_field")
        raw_details = obj["details_lines"]
        if not isinstance(raw_details, list) or len(raw_details) > MAX_HOME_DETAILS_LINES:
            raise ControlProtocolError("invalid_payload_field")
        selected_row_id = obj["selected_row_id"]
        if not isinstance(selected_row_id, str):
            raise ControlProtocolError("invalid_payload_field")
        parsed = cls(
            schema_version=schema_version,
            revision=_validate_non_neg_int(obj["revision"]),
            header_line=_validate_bounded_str(obj["header_line"]),
            selected_row_id=selected_row_id,
            rail_preferences=HomeRailPreferencesPayload.from_payload(
                obj["rail_preferences"]
            ),
            rail_sections=tuple(
                HomeRailSectionPayload.from_payload(item) for item in raw_sections
            ),
            details_lines=tuple(_validate_bounded_str(line) for line in raw_details),
            canvas=HomeCanvasPayload.from_payload(obj["canvas"]),
            pending_approvals=_validate_non_neg_int(obj["pending_approvals"]),
            active_work_count=_validate_non_neg_int(obj["active_work_count"]),
        )
        parsed.validate()
        return parsed

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> "HomeSnapshotResponse":
        if message.message_type != "home.snapshot.response":
            raise ControlProtocolError("unsupported_type")
        return cls.from_payload(message.payload)


@dataclass(frozen=True, slots=True)
class HomeCommandRequest:
    action: str
    row_id: str | None = None
    section_id: str | None = None
    open: bool | None = None
    control_id: str | None = None
    persist: bool | None = None

    def validate(self) -> None:
        if not isinstance(self.action, str) or self.action not in VALID_HOME_ACTIONS:
            raise ControlProtocolError("invalid_home_action")
        if self.open is not None and type(self.open) is not bool:
            raise ControlProtocolError("invalid_payload_field")
        if self.persist is not None and type(self.persist) is not bool:
            raise ControlProtocolError("invalid_payload_field")
        if self.action == "select_row":
            if any(
                val is not None
                for val in (self.section_id, self.open, self.control_id, self.persist)
            ):
                raise ControlProtocolError("invalid_payload_field")
            validate_home_identifier(self.row_id, err_code="invalid_home_row_id")
            return
        if self.action == "set_rail_section":
            if self.row_id is not None or self.control_id is not None:
                raise ControlProtocolError("invalid_payload_field")
            if (
                not isinstance(self.section_id, str)
                or self.section_id not in VALID_HOME_PREF_SECTION_IDS
            ):
                raise ControlProtocolError("invalid_home_section_id")
            if self.open is None:
                raise ControlProtocolError("invalid_payload_field")
            return
        if self.action == "toggle_rail_section":
            if any(
                val is not None for val in (self.row_id, self.open, self.control_id)
            ):
                raise ControlProtocolError("invalid_payload_field")
            if (
                not isinstance(self.section_id, str)
                or self.section_id not in VALID_HOME_PREF_SECTION_IDS
            ):
                raise ControlProtocolError("invalid_home_section_id")
            return
        if self.action == "activate_control":
            if any(
                val is not None
                for val in (self.row_id, self.section_id, self.open, self.persist)
            ):
                raise ControlProtocolError("invalid_payload_field")
            validate_home_identifier(
                self.control_id, err_code="invalid_home_control_id"
            )
            return
        # activate_primary | refresh
        if any(
            val is not None
            for val in (
                self.row_id,
                self.section_id,
                self.open,
                self.control_id,
                self.persist,
            )
        ):
            raise ControlProtocolError("invalid_payload_field")

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        payload: dict[str, Any] = {"action": self.action}
        if self.row_id is not None:
            payload["row_id"] = self.row_id
        if self.section_id is not None:
            payload["section_id"] = self.section_id
        if self.open is not None:
            payload["open"] = self.open
        if self.control_id is not None:
            payload["control_id"] = self.control_id
        if self.persist is not None:
            payload["persist"] = self.persist
        return payload

    def to_control_message(
        self, request_id: str, deadline_ms: int | None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.command.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> "HomeCommandRequest":
        if message.message_type != "home.command.request":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload,
            frozenset({"action"}),
            frozenset({"row_id", "section_id", "open", "control_id", "persist"}),
        )
        action = obj["action"]
        if not isinstance(action, str) or action not in VALID_HOME_ACTIONS:
            raise ControlProtocolError("invalid_home_action")
        if not frozenset(obj).issubset(_ALLOWED_COMMAND_KEYS[action]):
            raise ControlProtocolError("invalid_payload_field")
        parsed = cls(
            action=action,
            row_id=obj.get("row_id"),
            section_id=obj.get("section_id"),
            open=obj.get("open"),
            control_id=obj.get("control_id"),
            persist=obj.get("persist"),
        )
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class HomeCommandResponse:
    action: str
    accepted: bool
    revision: int
    snapshot: HomeSnapshotResponse | None = None
    navigation: HomeNavigationPayload | None = None
    persisted: bool | None = None
    reason: str | None = None

    def validate(self) -> None:
        if not isinstance(self.action, str) or self.action not in VALID_HOME_ACTIONS:
            raise ControlProtocolError("invalid_home_action")
        if type(self.accepted) is not bool:
            raise ControlProtocolError("invalid_payload_field")
        _validate_non_neg_int(self.revision)
        if self.persisted is not None and type(self.persisted) is not bool:
            raise ControlProtocolError("invalid_payload_field")
        if self.reason is not None:
            _validate_home_reason(self.reason)
        if self.snapshot is not None:
            self.snapshot.validate()
            if self.snapshot.revision != self.revision:
                raise ControlProtocolError("invalid_payload_field")
        if self.action in {"refresh", "select_row"}:
            if self.navigation is not None or self.persisted is not None:
                raise ControlProtocolError("invalid_payload_field")
            if self.accepted and self.snapshot is None:
                raise ControlProtocolError("invalid_payload_field")
        elif self.action in {"set_rail_section", "toggle_rail_section"}:
            if self.navigation is not None or self.persisted is None:
                raise ControlProtocolError("invalid_payload_field")
            if self.accepted and self.snapshot is None:
                raise ControlProtocolError("invalid_payload_field")
        else:
            # activate_primary | activate_control
            if self.snapshot is not None or self.persisted is not None:
                raise ControlProtocolError("invalid_payload_field")

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        payload: dict[str, Any] = {
            "action": self.action,
            "accepted": self.accepted,
            "revision": self.revision,
        }
        if self.snapshot is not None:
            payload["snapshot"] = self.snapshot.to_payload()
        if self.navigation is not None:
            payload["navigation"] = self.navigation.to_payload()
        if self.persisted is not None:
            payload["persisted"] = self.persisted
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> "HomeCommandResponse":
        if message.message_type != "home.command.response":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload,
            frozenset({"action", "accepted", "revision"}),
            frozenset({"snapshot", "navigation", "persisted", "reason"}),
        )
        parsed = cls(
            action=obj["action"],
            accepted=obj["accepted"],
            revision=obj["revision"],
            snapshot=(
                HomeSnapshotResponse.from_payload(obj["snapshot"])
                if "snapshot" in obj
                else None
            ),
            navigation=(
                HomeNavigationPayload.from_payload(obj["navigation"])
                if "navigation" in obj
                else None
            ),
            persisted=obj.get("persisted"),
            reason=obj.get("reason"),
        )
        parsed.validate()
        return parsed


@dataclass(frozen=True, slots=True)
class HomeChangedEvent:
    """Content-free coalescable change notification for Home (ADR-385 Rule 4)."""

    revision: int
    pending_approvals: int
    active_work_count: int
    selected_row_id: str

    def __post_init__(self) -> None:
        _validate_non_neg_int(self.revision)
        _validate_non_neg_int(self.pending_approvals)
        _validate_non_neg_int(self.active_work_count)
        if not isinstance(self.selected_row_id, str):
            raise ControlProtocolError("invalid_payload_field")
        if self.selected_row_id:
            validate_home_identifier(
                self.selected_row_id, err_code="invalid_home_row_id"
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "pending_approvals": self.pending_approvals,
            "active_work_count": self.active_work_count,
            "selected_row_id": self.selected_row_id,
        }

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.changed",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> "HomeChangedEvent":
        if message.message_type != "home.changed":
            raise ControlProtocolError("unsupported_type")
        obj = _validate_exact_keys(
            message.payload,
            frozenset(
                {
                    "revision",
                    "pending_approvals",
                    "active_work_count",
                    "selected_row_id",
                }
            ),
        )
        return cls(
            revision=obj["revision"],
            pending_approvals=obj["pending_approvals"],
            active_work_count=obj["active_work_count"],
            selected_row_id=obj["selected_row_id"],
        )


def _serialize_navigation(
    nav: HomeNavigationIntent | None,
) -> HomeNavigationPayload | None:
    if nav is None:
        return None
    return HomeNavigationPayload(
        target_route=nav.target_route,
        screen_context=dict(nav.screen_context),
    )


class HomeProtocolHandler:
    """Protocol dispatcher translating ``home.*`` frames onto :class:`HomeViewService`.

    Projects any unbounded or control-character raw ``item_id`` to a deterministic
    bounded wire id (``hid:<sha256[:24]>``) while passing valid ids through unchanged,
    and caps per-section rows/lines to keep every frame bounded.
    """

    def __init__(self, service: HomeViewService) -> None:
        self._service = service
        self._id_lock = threading.Lock()
        self._wire_to_raw_row_id: dict[str, str] = {}

    @property
    def service(self) -> HomeViewService:
        return self._service

    def _serialize_snapshot(self, snap: HomeViewSnapshot) -> HomeSnapshotResponse:
        raw_to_wire: dict[str, str] = {}
        wire_to_raw: dict[str, str] = {}
        seen_wire: set[str] = set()

        def _assign_wire_id(raw_id: str) -> str:
            if raw_id in raw_to_wire:
                return raw_to_wire[raw_id]
            candidate = _project_wire_id(raw_id)
            if candidate in seen_wire and wire_to_raw.get(candidate) != raw_id:
                suffix = 1
                base = candidate[: MAX_HOME_ID_CHARS - 8]
                while f"{base}:{suffix}" in seen_wire:
                    suffix += 1
                candidate = f"{base}:{suffix}"
            seen_wire.add(candidate)
            raw_to_wire[raw_id] = candidate
            wire_to_raw[candidate] = raw_id
            return candidate

        sections_out: list[HomeRailSectionPayload] = []
        included_raw_ids: set[str] = set()
        raw_selected = snap.triage.selected_row_id

        for section in snap.triage.sections:
            if section.section_id not in VALID_HOME_RAIL_SECTION_IDS:
                continue
            rows_list = list(section.rows)
            if len(rows_list) > MAX_HOME_SECTION_ROWS:
                capped = rows_list[:MAX_HOME_SECTION_ROWS]
                if raw_selected and not any(r.row_id == raw_selected for r in capped):
                    selected_match = next(
                        (r for r in rows_list[MAX_HOME_SECTION_ROWS:] if r.row_id == raw_selected),
                        None,
                    )
                    if selected_match is not None:
                        capped[-1] = selected_match
                rows_list = capped

            wire_rows: list[HomeRailRowPayload] = []
            for row in rows_list:
                if row.row_id in included_raw_ids:
                    continue
                included_raw_ids.add(row.row_id)
                wire_id = _assign_wire_id(row.row_id)
                wire_rows.append(
                    HomeRailRowPayload(
                        row_id=wire_id,
                        section_id=section.section_id,
                        glyph=_truncate_utf8(row.glyph),
                        title=_truncate_utf8(row.title),
                        age_label=_truncate_utf8(row.age_label),
                        source=_truncate_utf8(row.source),
                        status_category=_truncate_utf8(row.status_category),
                        detail_route=_truncate_utf8(row.detail_route),
                    )
                )
            sections_out.append(
                HomeRailSectionPayload(
                    section_id=section.section_id,
                    title=_truncate_utf8(section.title),
                    count=len(wire_rows),
                    empty_copy=_truncate_utf8(section.empty_copy),
                    rows=tuple(wire_rows),
                )
            )

        with self._id_lock:
            self._wire_to_raw_row_id = wire_to_raw

        selected_wire_id = (
            raw_to_wire.get(raw_selected, "") if raw_selected in included_raw_ids else ""
        )

        actions_out = tuple(
            HomeControlPayload(
                control_id=_project_wire_id(ctrl.control_id),
                label=_truncate_utf8(ctrl.label),
                target_route=_truncate_utf8(ctrl.target_route),
                applies_to=_truncate_utf8(ctrl.applies_to),
                target_id=(
                    _truncate_utf8(ctrl.target_id)
                    if ctrl.target_id is not None
                    else None
                ),
            )
            for ctrl in snap.triage.canvas.actions[:MAX_HOME_CANVAS_ACTIONS]
        )
        primary_ctrl_id = (
            _project_wire_id(snap.triage.canvas.primary_control_id)
            if snap.triage.canvas.primary_control_id
            else ""
        )
        response = HomeSnapshotResponse(
            schema_version=HOME_PROTOCOL_SCHEMA_VERSION,
            revision=snap.revision,
            header_line=_truncate_utf8(snap.triage.header_line),
            selected_row_id=selected_wire_id,
            rail_preferences=HomeRailPreferencesPayload(
                attention_open=bool(snap.rail_preferences.attention_open),
                running_open=bool(snap.rail_preferences.running_open),
                recent_open=bool(snap.rail_preferences.recent_open),
                details_open=bool(snap.rail_preferences.details_open),
            ),
            rail_sections=tuple(sections_out),
            details_lines=tuple(
                _truncate_utf8(line)
                for line in snap.triage.details_lines[:MAX_HOME_DETAILS_LINES]
            ),
            canvas=HomeCanvasPayload(
                title=_truncate_utf8(snap.triage.canvas.title),
                lines=tuple(
                    _truncate_utf8(line)
                    for line in snap.triage.canvas.lines[:MAX_HOME_CANVAS_LINES]
                ),
                primary_control_id=primary_ctrl_id,
                next_action_is_canvas=bool(snap.triage.canvas.next_action_is_canvas),
                next_action=HomeActionPayload(
                    action_id=_truncate_utf8(snap.triage.canvas.next_action.action_id),
                    label=_truncate_utf8(snap.triage.canvas.next_action.label),
                    target_route=_truncate_utf8(
                        snap.triage.canvas.next_action.target_route
                    ),
                    reason=_truncate_utf8(snap.triage.canvas.next_action.reason),
                ),
                actions=actions_out,
            ),
            pending_approvals=snap.pending_approvals,
            active_work_count=snap.active_work_count,
        )
        response.validate()
        return response

    def changed_event_from_snapshot(self, snap: HomeViewSnapshot) -> HomeChangedEvent:
        wire_snap = self._serialize_snapshot(snap)
        return HomeChangedEvent(
            revision=wire_snap.revision,
            pending_approvals=wire_snap.pending_approvals,
            active_work_count=wire_snap.active_work_count,
            selected_row_id=wire_snap.selected_row_id,
        )

    def handle_message(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "home.snapshot.request":
            return self._handle_snapshot(message)
        if message.message_type == "home.command.request":
            return self._handle_command(message)
        raise ControlProtocolError("unsupported_type")

    async def handle_message_async(self, message: ControlMessage) -> ControlMessage:
        """Async adapter for ``CanvasControlClient`` (sync dispatch for pure in-memory reads;
        offload I/O-backed callbacks inside the service reader/saver in Step 3)."""
        return self.handle_message(message)

    def _handle_snapshot(self, message: ControlMessage) -> ControlMessage:
        req = HomeSnapshotRequest.from_control_message(message)
        snap = self._service.refresh() if req.refresh else self._service.snapshot()
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.snapshot.response",
            message.request_id,
            None,
            self._serialize_snapshot(snap).to_payload(),
        )

    def _handle_command(self, message: ControlMessage) -> ControlMessage:
        req = HomeCommandRequest.from_control_message(message)

        if req.action == "refresh":
            snap = self._service.refresh()
            resp = HomeCommandResponse(
                action=req.action,
                accepted=True,
                revision=snap.revision,
                snapshot=self._serialize_snapshot(snap),
            )
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "home.command.response",
                message.request_id,
                None,
                resp.to_payload(),
            )

        if req.action == "select_row":
            assert req.row_id is not None
            with self._id_lock:
                raw_row_id = self._wire_to_raw_row_id.get(req.row_id, req.row_id)
            accepted, snap, reason = self._service.select_row(raw_row_id)
            resp = HomeCommandResponse(
                action=req.action,
                accepted=accepted,
                revision=snap.revision,
                snapshot=self._serialize_snapshot(snap) if accepted else None,
                reason=reason if not accepted else None,
            )
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "home.command.response",
                message.request_id,
                None,
                resp.to_payload(),
            )

        if req.action in {"set_rail_section", "toggle_rail_section"}:
            assert req.section_id is not None
            persist = True if req.persist is None else req.persist
            if req.action == "set_rail_section":
                assert req.open is not None
                accepted, snap, persisted, reason = self._service.set_rail_section(
                    req.section_id, req.open, persist=persist
                )
            else:
                accepted, snap, persisted, reason = self._service.toggle_rail_section(
                    req.section_id, persist=persist
                )
            resp = HomeCommandResponse(
                action=req.action,
                accepted=accepted,
                revision=snap.revision,
                snapshot=self._serialize_snapshot(snap) if accepted else None,
                persisted=persisted,
                reason=reason if not accepted else None,
            )
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "home.command.response",
                message.request_id,
                None,
                resp.to_payload(),
            )

        if req.action == "activate_primary":
            result = self._service.activate_primary_action()
            resp = HomeCommandResponse(
                action=req.action,
                accepted=result.accepted,
                revision=result.revision,
                navigation=_serialize_navigation(result.navigation),
                reason=result.reason,
            )
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "home.command.response",
                message.request_id,
                None,
                resp.to_payload(),
            )

        # activate_control
        assert req.control_id is not None
        result = self._service.activate_control(req.control_id)
        resp = HomeCommandResponse(
            action=req.action,
            accepted=result.accepted,
            revision=result.revision,
            navigation=_serialize_navigation(result.navigation),
            reason=result.reason,
        )
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.command.response",
            message.request_id,
            None,
            resp.to_payload(),
        )


def export_home_protocol_fixtures() -> dict[str, dict[str, Any]]:
    """Build the canonical deterministic golden Home protocol fixtures."""
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    dashboard_input = HomeDashboardInput(
        runtime_source="local",
        model_ready=True,
        console_ready=True,
        acp_ready=True,
        pending_approval_count=1,
        active_run_count=2,
        running_run_count=1,
        conversation_count=3,
        note_count=5,
        media_count=2,
        resume_kind=HOME_RESUME_KIND_CONVERSATION,
        resume_id="conv-42",
        resume_title="Architecture planning",
        resume_updated_at="2026-12-29T11:50:00+00:00",
        active_work_items=(
            HomeActiveWorkItem(
                item_id="run-approval-1",
                title="Approve repo patch",
                status="approval_required",
                source="Console",
                detail_route="chat",
                updated_at="2026-12-29T11:58:00+00:00",
            ),
            HomeActiveWorkItem(
                item_id="run-active-2",
                title="Index documentation",
                status="running",
                source="Library",
                detail_route="library",
                updated_at="2026-12-29T11:55:00+00:00",
            ),
        ),
    )
    service = HomeViewService(
        read_dashboard_input=lambda: dashboard_input,
        now_fn=lambda: now,
    )
    handler = HomeProtocolHandler(service)

    snap_req = HomeSnapshotRequest().to_control_message(
        "home-snap-1", FIXTURE_REQUEST_DEADLINE_MS
    )
    snap_resp = handler.handle_message(snap_req)

    cmd_req = HomeCommandRequest(
        action="select_row", row_id="run-active-2"
    ).to_control_message("home-cmd-1", FIXTURE_REQUEST_DEADLINE_MS)
    cmd_resp = handler.handle_message(cmd_req)

    nav_req = HomeCommandRequest(action="activate_primary").to_control_message(
        "home-cmd-nav-1", FIXTURE_REQUEST_DEADLINE_MS
    )
    nav_resp = handler.handle_message(nav_req)

    changed_evt = handler.changed_event_from_snapshot(
        service.snapshot()
    ).to_control_message("home-evt-1")

    messages = {
        "home_snapshot_response.json": snap_resp,
        "home_command_request.json": cmd_req,
        "home_command_response.json": cmd_resp,
        "home_command_activate_primary_response.json": nav_resp,
        "home_changed.json": changed_evt,
    }
    return {
        name: json.loads(encode_control_frame(msg)[4:].decode("utf-8"))
        for name, msg in messages.items()
    }
