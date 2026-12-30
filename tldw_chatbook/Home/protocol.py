"""Typed protocol surface for the Home destination (ADR-385 Rule 5 Step 2).

Uses ``tldw_chatbook.Canvas.control_protocol`` v3 framing and envelopes directly
(ADR-385 Rule 4: zero second framing). Strictly Textual-free and app-free.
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
from tldw_chatbook.Home.home_rail_state import HOME_RAIL_SECTION_IDS
from tldw_chatbook.Home.home_view_service import (
    HomeNavigationIntent,
    HomeViewService,
    HomeViewSnapshot,
)

#: Version of the Home destination payload schema carried inside ControlMessage.
HOME_PROTOCOL_SCHEMA_VERSION = 1

#: Upper bound on Home row/control identifier lengths across the wire boundary.
MAX_HOME_ID_CHARS = 128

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


def _validate_home_identifier(value: Any, *, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or not (1 <= len(value) <= MAX_HOME_ID_CHARS)
        or "\x00" in value
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)
    ):
        raise ControlProtocolError(f"invalid_home_{field_name}")
    return value


def _serialize_snapshot(snap: HomeViewSnapshot) -> dict[str, Any]:
    return {
        "schema_version": HOME_PROTOCOL_SCHEMA_VERSION,
        "revision": snap.revision,
        "header_line": snap.triage.header_line,
        "selected_row_id": snap.triage.selected_row_id,
        "rail_preferences": {
            "attention_open": bool(snap.rail_preferences.attention_open),
            "running_open": bool(snap.rail_preferences.running_open),
            "recent_open": bool(snap.rail_preferences.recent_open),
            "details_open": bool(snap.rail_preferences.details_open),
        },
        "rail_sections": [
            {
                "section_id": section.section_id,
                "title": section.title,
                "count": section.count,
                "empty_copy": section.empty_copy,
                "rows": [
                    {
                        "row_id": row.row_id,
                        "section_id": row.section_id,
                        "glyph": row.glyph,
                        "title": row.title,
                        "age_label": row.age_label,
                        "source": row.source,
                        "status_category": row.status_category,
                        "detail_route": row.detail_route,
                    }
                    for row in section.rows
                ],
            }
            for section in snap.triage.sections
        ],
        "details_lines": list(snap.triage.details_lines),
        "canvas": {
            "title": snap.triage.canvas.title,
            "lines": list(snap.triage.canvas.lines),
            "primary_control_id": snap.triage.canvas.primary_control_id,
            "next_action_is_canvas": bool(snap.triage.canvas.next_action_is_canvas),
            "next_action": {
                "action_id": snap.triage.canvas.next_action.action_id,
                "label": snap.triage.canvas.next_action.label,
                "target_route": snap.triage.canvas.next_action.target_route,
                "reason": snap.triage.canvas.next_action.reason,
            },
            "actions": [
                {
                    "control_id": ctrl.control_id,
                    "label": ctrl.label,
                    "target_route": ctrl.target_route,
                    "applies_to": ctrl.applies_to,
                    "target_id": ctrl.target_id,
                }
                for ctrl in snap.triage.canvas.actions
            ],
        },
        "pending_approvals": snap.pending_approvals,
        "active_work_count": snap.active_work_count,
    }


def _serialize_navigation(nav: HomeNavigationIntent | None) -> dict[str, Any] | None:
    if nav is None:
        return None
    return {
        "target_route": nav.target_route,
        "screen_context": dict(nav.screen_context),
    }


@dataclass(frozen=True, slots=True)
class HomeChangedEvent:
    """Content-free coalescable change notification for Home (ADR-385 Rule 4)."""

    revision: int
    pending_approvals: int
    active_work_count: int
    selected_row_id: str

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


class HomeProtocolHandler:
    """Stateless protocol dispatcher translating ``home.*`` frames onto :class:`HomeViewService`."""

    def __init__(self, service: HomeViewService) -> None:
        self._service = service

    @property
    def service(self) -> HomeViewService:
        return self._service

    def changed_event_from_snapshot(self, snap: HomeViewSnapshot) -> HomeChangedEvent:
        return HomeChangedEvent(
            revision=snap.revision,
            pending_approvals=snap.pending_approvals,
            active_work_count=snap.active_work_count,
            selected_row_id=snap.triage.selected_row_id,
        )

    def handle_message(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "home.snapshot.request":
            return self._handle_snapshot(message)
        if message.message_type == "home.command.request":
            return self._handle_command(message)
        raise ControlProtocolError("unsupported_type")

    async def handle_message_async(self, message: ControlMessage) -> ControlMessage:
        return self.handle_message(message)

    def _handle_snapshot(self, message: ControlMessage) -> ControlMessage:
        raw_refresh = message.payload.get("refresh", False)
        if type(raw_refresh) is not bool:
            raise ControlProtocolError("invalid_payload_field")
        snap = self._service.refresh() if raw_refresh else self._service.snapshot()
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.snapshot.response",
            message.request_id,
            None,
            _serialize_snapshot(snap),
        )

    def _handle_command(self, message: ControlMessage) -> ControlMessage:
        payload: Mapping[str, Any] = message.payload
        action = payload.get("action")
        if not isinstance(action, str) or action not in VALID_HOME_ACTIONS:
            raise ControlProtocolError("invalid_home_action")
        if not frozenset(payload).issubset(_ALLOWED_COMMAND_KEYS[action]):
            raise ControlProtocolError("invalid_payload_field")

        if action == "refresh":
            snap = self._service.refresh()
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "home.command.response",
                message.request_id,
                None,
                {
                    "action": action,
                    "accepted": True,
                    "revision": snap.revision,
                    "snapshot": _serialize_snapshot(snap),
                },
            )

        if action == "select_row":
            row_id = _validate_home_identifier(payload.get("row_id"), field_name="row_id")
            accepted, snap, reason = self._service.select_row(row_id)
            resp: dict[str, Any] = {
                "action": action,
                "accepted": accepted,
                "revision": snap.revision,
            }
            if accepted:
                resp["snapshot"] = _serialize_snapshot(snap)
            elif reason is not None:
                resp["reason"] = reason
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "home.command.response",
                message.request_id,
                None,
                resp,
            )

        if action in {"set_rail_section", "toggle_rail_section"}:
            section_id = payload.get("section_id")
            if not isinstance(section_id, str) or section_id not in HOME_RAIL_SECTION_IDS:
                raise ControlProtocolError("invalid_home_section_id")
            persist = payload.get("persist", True)
            if type(persist) is not bool:
                raise ControlProtocolError("invalid_payload_field")
            if action == "set_rail_section":
                open_state = payload.get("open")
                if type(open_state) is not bool:
                    raise ControlProtocolError("invalid_payload_field")
                accepted, snap, persisted, reason = self._service.set_rail_section(
                    section_id, open_state, persist=persist
                )
            else:
                accepted, snap, persisted, reason = self._service.toggle_rail_section(
                    section_id, persist=persist
                )
            resp = {
                "action": action,
                "accepted": accepted,
                "revision": snap.revision,
                "persisted": persisted,
            }
            if accepted:
                resp["snapshot"] = _serialize_snapshot(snap)
            elif reason is not None:
                resp["reason"] = reason
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "home.command.response",
                message.request_id,
                None,
                resp,
            )

        if action == "activate_primary":
            result = self._service.activate_primary_action()
            snap = self._service.snapshot()
            resp = {
                "action": action,
                "accepted": result.accepted,
                "revision": snap.revision,
            }
            nav_payload = _serialize_navigation(result.navigation)
            if nav_payload is not None:
                resp["navigation"] = nav_payload
            if result.reason is not None:
                resp["reason"] = result.reason
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "home.command.response",
                message.request_id,
                None,
                resp,
            )

        # activate_control
        control_id = _validate_home_identifier(
            payload.get("control_id"), field_name="control_id"
        )
        result = self._service.activate_control(control_id)
        snap = self._service.snapshot()
        resp = {
            "action": action,
            "accepted": result.accepted,
            "revision": snap.revision,
        }
        nav_payload = _serialize_navigation(result.navigation)
        if nav_payload is not None:
            resp["navigation"] = nav_payload
        if result.reason is not None:
            resp["reason"] = result.reason
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.command.response",
            message.request_id,
            None,
            resp,
        )
