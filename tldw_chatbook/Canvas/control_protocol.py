"""Private authenticated control channel for served Canvas sessions.

The textual-serve parent is deliberately only a bounded transport.  One
Chatbook child owns conversation scope and Canvas authority; the per-child
secret carried in its spawn environment only lets that child attach to its
matching transport slot.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import secrets
import struct
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .limits import CanvasLimits, validate_opaque_identifier

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_remote_models import (
        ConsoleEventBuffer,
        ConsoleHostIdentity,
    )

CONTROL_PROTOCOL_VERSION = 3
# A generated download may carry 10 MiB of decoded bytes as a base64 data URL.
# Keep the private frame closed to that documented V1 ceiling plus a small JSON
# envelope allowance; this is not an unbounded general-purpose transport.
MAX_CONTROL_VALUE_BYTES = (
    (CanvasLimits().download_payload_bytes + 2) // 3
) * 4 + 64 * 1024
MAX_CONTROL_FRAME_BYTES = MAX_CONTROL_VALUE_BYTES + 256 * 1024
DEFAULT_MAX_PENDING_REQUESTS = 32
DEFAULT_MAX_QUEUED_EVENTS = 64

_ENV_HOST = "CHATBOOK_CANVAS_CONTROL_HOST"
_ENV_PORT = "CHATBOOK_CANVAS_CONTROL_PORT"
_ENV_CHILD_ID = "CHATBOOK_CANVAS_CONTROL_CHILD_ID"
_ENV_SECRET = "CHATBOOK_CANVAS_CONTROL_SECRET"
_ENV_VERSION = "CHATBOOK_CANVAS_CONTROL_VERSION"

_ENVELOPE_FIELDS = frozenset(
    {"version", "type", "request_id", "deadline_ms", "payload"}
)
_REQUEST_REPLY = {
    "scope.snapshot.request": "scope.snapshot.response",
    "canvas.list.request": "canvas.list.response",
    "canvas.read.request": "canvas.read.response",
    "selection.request": "selection.response",
    "canvas.events.request": "canvas.events.response",
    "bridge.request": "bridge.response",
    "bridge.decision.request": "bridge.decision.response",
    "relay.decide.request": "relay.decide.response",
    "console.snapshot.request": "console.snapshot.response",
    "console.reply_tail.request": "console.reply_tail.response",
    "console.events.request": "console.events.response",
    "console.ticket.request": "console.ticket.response",
    "console.command.request": "console.command.response",
    "console.receipt.request": "console.receipt.response",
    "logs.snapshot.request": "logs.snapshot.response",
    "logs.command.request": "logs.command.response",
    "home.snapshot.request": "home.snapshot.response",
    "home.command.request": "home.command.response",
    "acp.snapshot.request": "acp.snapshot.response",
    "acp.command.request": "acp.command.response",
    "plugins.snapshot.request": "plugins.snapshot.response",
    "plugins.command.request": "plugins.command.response",
    "kanban.snapshot.request": "kanban.snapshot.response",
    "kanban.command.request": "kanban.command.response",
    "schedules.snapshot.request": "schedules.snapshot.response",
    "schedules.command.request": "schedules.command.response",
    "workflows.snapshot.request": "workflows.snapshot.response",
    "workflows.command.request": "workflows.command.response",
    "calendar.snapshot.request": "calendar.snapshot.response",
    "calendar.command.request": "calendar.command.response",
    "watchlists.snapshot.request": "watchlists.snapshot.response",
    "watchlists.command.request": "watchlists.command.response",
    "writing.snapshot.request": "writing.snapshot.response",
    "writing.command.request": "writing.command.response",
    "shell.handoff.request": "shell.handoff.response",
    "health.request": "health.response",
    "shutdown.request": "shutdown.response",
}
_RESPONSE_TYPES = frozenset(_REQUEST_REPLY.values())
_REQUEST_TYPES = frozenset(_REQUEST_REPLY)
_MESSAGE_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "auth.request": (
        frozenset({"child_id", "secret", "runtime_snapshot_id"}),
        frozenset(),
    ),
    "auth.response": (frozenset({"status", "host_identity"}), frozenset()),
    "scope.snapshot.request": (frozenset(), frozenset()),
    "scope.snapshot.response": (
        frozenset(
            {
                "session_id",
                "conversation_id",
                "active_message_ids",
                "selected_canvas_id",
                "selected_revision_id",
                "run_id",
                "selection_generation",
            }
        ),
        frozenset(),
    ),
    "canvas.list.request": (frozenset(), frozenset()),
    "canvas.list.response": (frozenset({"canvases"}), frozenset()),
    "canvas.read.request": (
        frozenset({"canvas_id"}),
        frozenset({"revision_id"}),
    ),
    "canvas.read.response": (
        frozenset(
            {
                "canvas_id",
                "revision_id",
                "title",
                "content_sha256",
                "source_bytes",
                "render_metadata",
            }
        ),
        frozenset(),
    ),
    "selection.request": (
        frozenset(
            {
                "action",
                "expected_session_id",
                "expected_canvas_id",
                "expected_revision_id",
                "expected_selection_generation",
            }
        ),
        frozenset({"canvas_id", "revision_id", "title"}),
    ),
    "selection.response": (
        frozenset({"canvas_id", "revision_id", "following", "selection_generation"}),
        frozenset(),
    ),
    "canvas.events": (
        frozenset({"event_id", "kind", "canvas_id", "revision_id", "metadata"}),
        frozenset(),
    ),
    "canvas.events.request": (frozenset(), frozenset({"after_event_id"})),
    "canvas.events.response": (frozenset({"events"}), frozenset()),
    "bridge.request": (frozenset({"request"}), frozenset()),
    "bridge.response": (
        frozenset({"request_id", "preparation_nonce", "presentation"}),
        frozenset(),
    ),
    "bridge.decision.request": (
        frozenset({"request_id", "preparation_nonce", "approved"}),
        frozenset(),
    ),
    "bridge.decision.response": (
        frozenset({"request_id", "status"}),
        frozenset(),
    ),
    "relay.approval.raised": (
        frozenset({"round_id", "session_id", "calls", "timeout_seconds"}),
        frozenset(),
    ),
    "relay.approval.cleared": (
        frozenset({"round_id", "resolution"}),
        frozenset(),
    ),
    "relay.run.status": (frozenset({"session_id", "status"}), frozenset()),
    "relay.decide.request": (frozenset({"round_id", "decisions"}), frozenset()),
    "relay.decide.response": (frozenset({"round_id", "delivered"}), frozenset()),
    "console.snapshot.request": (frozenset({"request"}), frozenset()),
    "console.snapshot.response": (frozenset({"snapshot"}), frozenset()),
    "console.reply_tail.request": (frozenset({"request"}), frozenset()),
    "console.reply_tail.response": (frozenset({"tail"}), frozenset()),
    "console.events.request": (frozenset({"request"}), frozenset()),
    "console.events.response": (frozenset({"batch"}), frozenset()),
    "console.ticket.request": (frozenset({"request"}), frozenset()),
    "console.ticket.response": (frozenset({"ticket"}), frozenset()),
    "console.command.request": (frozenset({"request"}), frozenset()),
    "console.command.response": (frozenset({"receipt"}), frozenset()),
    "console.receipt.request": (frozenset({"request"}), frozenset()),
    "console.receipt.response": (frozenset({"receipt"}), frozenset()),
    "console.changed": (frozenset({"sequence"}), frozenset({"reset_required"})),
    "logs.snapshot.request": (frozenset(), frozenset({"reseed"})),
    "logs.snapshot.response": (
        frozenset(
            {
                "schema_version",
                "revision",
                "seeded_through",
                "is_empty",
                "rendered",
                "rendered_count",
                "visible_total",
                "total_buffered",
                "max_records",
                "level_chip",
                "filter_text",
                "chip_counts",
                "paused",
                "pending_while_paused",
                "status_line",
                "error_count",
                "header_status",
                "header_label",
                "error_row_indices",
            }
        ),
        frozenset(),
    ),
    "logs.command.request": (
        frozenset({"action"}),
        frozenset({"level_chip", "filter_text", "paused", "persist"}),
    ),
    "logs.command.response": (
        frozenset({"action", "accepted", "revision"}),
        frozenset({"snapshot", "copy", "persisted", "reason"}),
    ),
    "logs.changed": (
        frozenset(
            {
                "revision",
                "total_buffered",
                "error_count",
                "paused",
                "pending_while_paused",
            }
        ),
        frozenset(),
    ),
    "home.snapshot.request": (frozenset(), frozenset({"refresh"})),
    "home.snapshot.response": (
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
        frozenset(),
    ),
    "home.command.request": (
        frozenset({"action"}),
        frozenset({"row_id", "section_id", "open", "control_id", "persist"}),
    ),
    "home.command.response": (
        frozenset({"action", "accepted", "revision"}),
        frozenset({"snapshot", "navigation", "persisted", "reason"}),
    ),
    "home.changed": (
        frozenset(
            {
                "revision",
                "pending_approvals",
                "active_work_count",
                "selected_row_id",
            }
        ),
        frozenset(),
    ),
    "acp.snapshot.request": (frozenset(), frozenset({"refresh"})),
    "acp.snapshot.response": (
        frozenset(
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
        ),
        frozenset(),
    ),
    "acp.command.request": (
        frozenset({"action"}),
        frozenset({"title"}),
    ),
    "acp.command.response": (
        frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
        frozenset({"snapshot", "follow_intent", "reason"}),
    ),
    "acp.changed": (
        frozenset(
            {
                "revision",
                "process_status",
                "runtime_configured",
                "has_session_payload",
                "session_id",
            }
        ),
        frozenset(),
    ),
    "plugins.snapshot.request": (frozenset(), frozenset({"refresh"})),
    "plugins.snapshot.response": (
        frozenset(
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
        ),
        frozenset(),
    ),
    "plugins.command.request": (
        frozenset({"action"}),
        frozenset({"view", "query", "page", "item_id", "source_id", "installation_id"}),
    ),
    "plugins.command.response": (
        frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
        frozenset({"snapshot", "reason"}),
    ),
    "plugins.changed": (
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
        frozenset(),
    ),
    "kanban.snapshot.request": (frozenset(), frozenset({"refresh"})),
    "kanban.snapshot.response": (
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
    ),
    "kanban.command.request": (
        frozenset({"action"}),
        frozenset(
            {
                "board_key",
                "column",
                "card_id",
                "text",
                "priority",
                "label",
                "direction",
                "title",
                "status",
                "description",
                "due_date",
                "labels",
                "assignees",
                "milestone",
                "clear_priority",
                "clear_due_date",
                "clear_milestone",
                "target_status",
                "delta",
                "checklist_id",
                "item_id",
                "checked",
            }
        ),
    ),
    "kanban.command.response": (
        frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
        frozenset({"snapshot", "reason"}),
    ),
    "kanban.changed": (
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
        frozenset(),
    ),
    "schedules.snapshot.request": (frozenset(), frozenset({"refresh"})),
    "schedules.snapshot.response": (
        frozenset(
            {
                "schema_version",
                "revision",
                "view",
                "chip",
                "filter_text",
                "liveness_state",
                "liveness_line",
                "sync_status_line",
                "status_line",
                "total_queue_count",
                "active_count",
                "paused_count",
                "completed_count",
                "unread_results_count",
                "total_results_count",
                "open_conflicts_count",
                "selected_row_id",
                "queue_rows",
                "result_rows",
                "conflict_rows",
                "capabilities",
            }
        ),
        frozenset(
            {
                "selected_queue_detail",
                "selected_result_detail",
                "selected_conflict_detail",
            }
        ),
    ),
    "schedules.command.request": (
        frozenset({"action"}),
        frozenset(
            {
                "view",
                "chip",
                "filter_text",
                "row_id",
                "direction",
                "task_id",
                "title",
                "schedule_kind",
                "cron",
                "run_at",
                "body",
                "timezone_name",
                "result_id",
                "review_state",
                "review_note",
                "incident_id",
            }
        ),
    ),
    "schedules.command.response": (
        frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
        frozenset({"snapshot", "reason"}),
    ),
    "schedules.changed": (
        frozenset(
            {
                "revision",
                "view",
                "active_count",
                "unread_results_count",
                "open_conflicts_count",
                "liveness_state",
            }
        ),
        frozenset(),
    ),
    "workflows.snapshot.request": (frozenset(), frozenset({"refresh"})),
    "workflows.snapshot.response": (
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
    ),
    "workflows.command.request": (
        frozenset({"action"}),
        frozenset(
            {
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
            }
        ),
    ),
    "workflows.command.response": (
        frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
        frozenset({"snapshot", "reason"}),
    ),
    "workflows.changed": (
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
        frozenset(),
    ),
    "calendar.snapshot.request": (frozenset(), frozenset({"refresh"})),
    "calendar.snapshot.response": (
        frozenset(
            {
                "schema_version",
                "revision",
                "source_mode",
                "view_mode",
                "anchor_date",
                "window_start",
                "window_end",
                "timezone",
                "header_line",
                "status_line",
                "route_disabled",
                "partial",
                "error_message",
                "warnings",
                "filters",
                "capabilities",
                "calendars",
                "items",
                "selected_item_id",
                "day_buckets",
                "sync",
                "total_items_in_window",
                "visible_item_count",
                "truncated",
            }
        ),
        frozenset({"selected_item"}),
    ),
    "calendar.command.request": (
        frozenset({"action"}),
        frozenset(
            {
                "view_mode",
                "delta",
                "day",
                "item_id",
                "direction",
                "query",
                "calendar_ids",
                "show_local",
                "show_provider",
                "show_scheduled",
                "show_events",
                "show_todos",
                "source_mode",
                "anchor_date",
                "calendar_item_id",
                "name",
                "description",
                "color",
                "timezone",
                "calendar_id",
                "kind",
                "title",
                "location",
                "start_at",
                "end_at",
                "due_at",
                "all_day",
                "status",
                "rrule",
                "scope",
                "occurrence_start",
                "target_calendar_id",
                "body",
                "tags",
                "target_type",
                "target_id",
                "label",
                "link_id",
                "schedule_kind",
                "run_at",
                "cron",
                "sync_op",
                "account_id",
                "binding_id",
                "remote_calendar_id",
                "remote_display_name",
                "enabled",
            }
        ),
    ),
    "calendar.command.response": (
        frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
        frozenset({"snapshot", "navigation", "reason"}),
    ),
    "calendar.changed": (
        frozenset(
            {
                "revision",
                "view_mode",
                "source_mode",
                "visible_item_count",
            }
        ),
        frozenset(),
    ),
    "watchlists.snapshot.request": (frozenset(), frozenset({"refresh"})),
    "watchlists.snapshot.response": (
        frozenset(
            {
                "schema_version",
                "revision",
                "backend",
                "section",
                "header_line",
                "status_line",
                "partial",
                "error_message",
                "warnings",
                "filters",
                "capabilities",
                "watchlists",
                "items",
                "selected_item_id",
                "sources",
                "selected_source_id",
                "runs",
                "selected_run_id",
                "rules",
                "selected_rule_id",
                "notifications",
                "briefings",
                "selected_briefing_body",
                "overview",
                "truncated",
            }
        ),
        frozenset(
            {
                "selected_item",
                "selected_run_detail",
                "selected_notification_id",
                "selected_briefing_id",
            }
        ),
    ),
    "watchlists.command.request": (
        frozenset({"action"}),
        frozenset(
            {
                "section",
                "backend",
                "scope_kind",
                "watchlist_id",
                "source_id",
                "item_status",
                "query",
                "unread_notifications_only",
                "direction",
                "row_id",
                "run_id",
                "briefing_id",
                "item_id",
                "status",
                "flagged",
                "name",
                "url",
                "source_type",
                "active",
                "tags",
                "description",
                "assigned",
                "condition_type",
                "severity",
                "job_id",
                "rule_id",
                "enabled",
                "notification_id",
                "is_read",
            }
        ),
    ),
    "watchlists.command.response": (
        frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
        frozenset({"snapshot", "reason"}),
    ),
    "watchlists.changed": (
        frozenset(
            {
                "revision",
                "backend",
                "section",
                "unread_items",
                "unread_notifications",
            }
        ),
        frozenset(),
    ),
    "writing.snapshot.request": (frozenset(), frozenset({"refresh"})),
    "writing.snapshot.response": (
        frozenset(
            {
                "schema_version",
                "revision",
                "backend",
                "mode",
                "section",
                "filter_query",
                "status_filter",
                "selected_project_id",
                "selected_scene_id",
                "selected_outline_row_id",
                "selected_trash_id",
                "selected_bible_kind",
                "selected_bible_id",
                "projects",
                "outline",
                "versions",
                "trash",
                "bible_entries",
                "overview",
                "capabilities",
                "header_line",
                "status_line",
                "warnings",
                "error_message",
            }
        ),
        frozenset({"selected_version_number", "active_scene"}),
    ),
    "writing.command.request": (
        frozenset({"action"}),
        frozenset(
            {
                "section",
                "mode",
                "backend",
                "query",
                "status_filter",
                "project_id",
                "row_id",
                "delta",
                "version_number",
                "trash_id",
                "bible_kind",
                "entry_id",
                "scene_id",
                "manuscript_id",
                "chapter_id",
                "entity_kind",
                "entity_id",
                "title",
                "subtitle",
                "author",
                "genre",
                "target_word_count",
                "body_markdown",
                "synopsis",
                "status",
                "label",
                "name",
                "summary",
                "world_kind",
                "expected_version",
            }
        ),
    ),
    "writing.command.response": (
        frozenset({"action", "accepted", "revision"}),
        frozenset({"snapshot", "reason"}),
    ),
    "writing.changed": (
        frozenset(
            {
                "revision",
                "backend",
                "mode",
                "section",
                "selected_project_id",
                "selected_scene_id",
                "scene_count",
                "total_words",
            }
        ),
        frozenset(),
    ),
    "shell.handoff.request": (
        frozenset({"handoff_id", "destination"}),
        frozenset({"late_keys"}),
    ),
    "shell.handoff.response": (
        frozenset({"handoff_id", "accepted"}),
        frozenset({"destination", "reason"}),
    ),
    "shell.handoff.returned": (
        frozenset({"handoff_id", "return_destination"}),
        frozenset({"late_keys", "reason"}),
    ),
    "health.request": (frozenset(), frozenset()),
    "health.response": (frozenset({"status"}), frozenset({"handoff_supported"})),
    "shutdown.request": (frozenset(), frozenset()),
    "shutdown.response": (frozenset({"status"}), frozenset()),
    "control.cancel": (frozenset({"request_id"}), frozenset()),
    "control.error": (frozenset({"code"}), frozenset()),
}
# Child→parent push frames the broker queues per child alongside canvas
# activity; anything else a child sends unsolicited stays an error.
_CHILD_EVENT_TYPES = frozenset(
    {
        "canvas.events",
        "console.changed",
        "relay.approval.raised",
        "relay.approval.cleared",
        "relay.run.status",
        "logs.changed",
        "home.changed",
        "acp.changed",
        "plugins.changed",
        "kanban.changed",
        "schedules.changed",
        "workflows.changed",
        "calendar.changed",
        "watchlists.changed",
        "writing.changed",
        "shell.handoff.returned",
    }
)
# Non-idempotent lifecycle push events routed through a dedicated bounded queue
# so ConsoleEventBuffer reset_required / overflow can never drop them (ADR-385 Rule 3).
_LIFECYCLE_EVENT_TYPES = frozenset({"shell.handoff.returned"})
# Coalescable content-free push events (ADR-385 Rule 4: overflow is not a fault;
# a newer event supersedes any older queued copy of the same type).
_COALESCABLE_EVENT_TYPES = frozenset(
    {
        "logs.changed",
        "home.changed",
        "acp.changed",
        "plugins.changed",
        "kanban.changed",
        "schedules.changed",
        "workflows.changed",
        "calendar.changed",
        "watchlists.changed",
        "writing.changed",
    }
)
# The relay subset a child may push through `CanvasControlClient.send_relay_event`
# (ADR-236). `canvas.events` stays on `send_event`, which derives its request
# id from the payload's own `event_id`.
_RELAY_EVENT_TYPES = frozenset(
    _CHILD_EVENT_TYPES - {"canvas.events"} - _COALESCABLE_EVENT_TYPES
)


class ControlProtocolError(RuntimeError):
    """Bounded protocol failure identified only by a stable error code."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not (1 <= len(value) <= 200):
        raise ControlProtocolError(f"invalid_{field_name}")
    if any(ord(character) < 0x21 or ord(character) > 0x7E for character in value):
        raise ControlProtocolError(f"invalid_{field_name}")
    return value


def _secret_bytes(value: object) -> bytes | None:
    """Return the bounded ASCII secret representation accepted by compare_digest."""

    if not isinstance(value, str) or not (32 <= len(value) <= 128):
        return None
    try:
        return value.encode("ascii")
    except UnicodeEncodeError:
        return None


def _snapshot_identity(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ControlProtocolError("invalid_runtime_snapshot_id")
    return value


def _validate_json(value: object, *, depth: int = 0) -> None:
    if depth > 16:
        raise ControlProtocolError("payload_too_deep")
    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str):
            try:
                encoded_len = len(value.encode("utf-8"))
            except UnicodeEncodeError:
                raise ControlProtocolError("invalid_payload_field") from None
            if encoded_len > MAX_CONTROL_VALUE_BYTES:
                raise ControlProtocolError("payload_value_too_large")
        return
    if isinstance(value, list):
        if len(value) > 5000:
            raise ControlProtocolError("payload_collection_too_large")
        for child in value:
            _validate_json(child, depth=depth + 1)
        return
    if isinstance(value, Mapping):
        if len(value) > 5000:
            raise ControlProtocolError("payload_collection_too_large")
        for key, child in value.items():
            if not isinstance(key, str) or len(key) > 100:
                raise ControlProtocolError("invalid_payload_key")
            _validate_json(child, depth=depth + 1)
        return
    raise ControlProtocolError("invalid_payload_value")


def _console_json_budget(value: object, remaining: int = 64 * 1024) -> int:
    """Bound Console envelopes before JSON serialization allocates a frame."""
    if isinstance(value, str):
        remaining -= 2
        for character in value:
            ordinal = ord(character)
            remaining -= (
                6
                if ordinal < 32 or ordinal > 127
                else 2
                if character in {'"', "\\"}
                else 1
            )
            if remaining < 0:
                break
    elif isinstance(value, Mapping):
        remaining -= 2
        for key, child in value.items():
            remaining = _console_json_budget(
                child, _console_json_budget(key, remaining) - 2
            )
    elif isinstance(value, list):
        remaining -= 2
        for child in value:
            remaining = _console_json_budget(child, remaining - 1)
    else:
        remaining -= len(str(value)) + 1
    if remaining < 0:
        raise ControlProtocolError("console_payload_too_large")
    return remaining


def _validate_payload(message_type: str, payload: object) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ControlProtocolError("invalid_payload")
    required, optional = _MESSAGE_FIELDS[message_type]
    keys = frozenset(payload)
    if missing := required - keys:
        del missing
        raise ControlProtocolError("missing_payload_field")
    if keys - required - optional:
        raise ControlProtocolError("unknown_payload_field")
    copied = dict(payload)
    if message_type == "auth.response":
        from tldw_chatbook.Chat.console_remote_models import ConsoleHostIdentity

        try:
            copied["host_identity"] = ConsoleHostIdentity.model_validate(
                copied["host_identity"]
            ).model_dump()
        except (ValueError, TypeError) as error:
            raise ControlProtocolError("invalid_host_identity") from error
    _validate_json(copied)
    if message_type.startswith("console."):
        _console_json_budget(copied)
    _validate_typed_fields(copied)
    if message_type == "shell.handoff.response":
        if copied["accepted"] and "destination" not in copied:
            raise ControlProtocolError("invalid_payload_field")
        if not copied["accepted"] and "destination" in copied:
            raise ControlProtocolError("invalid_payload_field")
    if message_type in {
        "shell.handoff.response",
        "shell.handoff.returned",
    } and "reason" in copied:
        reason = copied["reason"]
        if (
            not isinstance(reason, str)
            or not (1 <= len(reason) <= 128)
            or any(not (0x20 <= ord(ch) <= 0x7E) for ch in reason)
        ):
            raise ControlProtocolError("invalid_payload_field")
    for key in ("snapshot", "tail", "batch", "ticket", "receipt"):
        if (
            key in copied
            and not isinstance(copied[key], Mapping)
            and not (
                message_type == "console.receipt.response"
                and key == "receipt"
                and copied[key] is None
            )
        ):
            raise ControlProtocolError("invalid_payload_field")
    return MappingProxyType(copied)


def _validate_typed_fields(payload: Mapping[str, Any]) -> None:
    """Apply the common scalar/container types used by protocol payloads."""

    string_fields = {
        "child_id",
        "secret",
        "status",
        "session_id",
        "conversation_id",
        "run_id",
        "canvas_id",
        "revision_id",
        "title",
        "content_sha256",
        "action",
        "event_id",
        "kind",
        "request_id",
        "preparation_nonce",
        "code",
        "round_id",
        "resolution",
        "level_chip",
        "filter_text",
        "status_line",
        "header_status",
        "header_label",
        "reason",
        "destination",
        "handoff_id",
        "header_line",
        "selected_row_id",
        "row_id",
        "section_id",
        "control_id",
        "process_status",
        "display_process_status",
        "title_state",
        "state_summary",
        "runtime_id",
        "runtime_display_name",
        "runtime_version",
        "session_display_name",
        "session_status",
        "command_display",
        "process_recovery",
        "follow_label",
        "follow_disabled_reason",
        "launch_reason",
        "list_row_label",
        "list_row_badges",
        "session_detail_title",
        "runtime_line",
        "session_line",
        "message",
        "severity",
        "view",
        "query",
        "workspace_label",
        "scope_line",
        "authority_status",
        "detail_text",
        "readme_text",
        "item_id",
        "source_id",
        "installation_id",
    }
    nullable_string_fields = {
        "selected_canvas_id",
        "selected_revision_id",
        "after_event_id",
        "return_destination",
        "started_at",
        "workspace_id",
        "selected_item_id",
    }
    mapping_fields = {
        "render_metadata",
        "metadata",
        "request",
        "presentation",
        "decisions",
        "chip_counts",
        "snapshot",
        "tail",
        "copy",
        "rail_preferences",
        "canvas",
        "navigation",
        "follow_intent",
    }
    bool_fields = {
        "following",
        "approved",
        "delivered",
        "reset_required",
        "reseed",
        "is_empty",
        "paused",
        "persist",
        "accepted",
        "persisted",
        "handoff_supported",
        "refresh",
        "open",
        "runtime_configured",
        "has_session_payload",
        "launch_available",
        "stop_available",
        "has_previous",
        "has_next",
        "stale_cache",
    }
    non_negative_int_fields = {
        "source_bytes",
        "sequence",
        "after_sequence",
        "timeout_seconds",
        "schema_version",
        "revision",
        "seeded_through",
        "rendered_count",
        "visible_total",
        "total_buffered",
        "max_records",
        "pending_while_paused",
        "error_count",
        "pending_approvals",
        "active_work_count",
        "page",
        "row_count",
    }
    for key, value in payload.items():
        if key == "runtime_snapshot_id":
            _snapshot_identity(value)
        if key in {
            "selection_generation",
            "expected_selection_generation",
            "expected_session_id",
            "expected_canvas_id",
            "expected_revision_id",
        }:
            try:
                validate_opaque_identifier(value, field_name="selection expectation")
            except ValueError:
                raise ControlProtocolError("invalid_payload_field") from None
        if key in string_fields and not isinstance(value, str):
            raise ControlProtocolError("invalid_payload_field")
        if (
            key in nullable_string_fields
            and value is not None
            and not isinstance(value, str)
        ):
            raise ControlProtocolError("invalid_payload_field")
        if key in mapping_fields and not isinstance(value, Mapping):
            raise ControlProtocolError("invalid_payload_field")
        if key in bool_fields and type(value) is not bool:
            raise ControlProtocolError("invalid_payload_field")
        if key in {"events", "canvases"} and not isinstance(value, list):
            raise ControlProtocolError("invalid_payload_field")
        if key in non_negative_int_fields and (
            not isinstance(value, int) or isinstance(value, bool) or value < 0
        ):
            raise ControlProtocolError("invalid_payload_field")
        if (
            key == "process_id"
            and value is not None
            and (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
                or value > 0xFFFFFFFF
            )
        ):
            raise ControlProtocolError("invalid_payload_field")
        if key == "active_message_ids" and (
            not isinstance(value, list)
            or any(not isinstance(item, str) for item in value)
        ):
            raise ControlProtocolError("invalid_payload_field")
        if key == "calls" and (
            not isinstance(value, list)
            or any(not isinstance(item, Mapping) for item in value)
        ):
            raise ControlProtocolError("invalid_payload_field")
        if key == "rendered" and (
            not isinstance(value, list)
            or any(not isinstance(item, Mapping) for item in value)
        ):
            raise ControlProtocolError("invalid_payload_field")
        if key == "rail_sections" and (
            not isinstance(value, list)
            or any(not isinstance(item, Mapping) for item in value)
        ):
            raise ControlProtocolError("invalid_payload_field")
        if key in {"plugin_rows", "plugin_actions"} and (
            not isinstance(value, list)
            or any(not isinstance(item, Mapping) for item in value)
        ):
            raise ControlProtocolError("invalid_payload_field")
        if key == "details_lines" and (
            not isinstance(value, list)
            or any(not isinstance(item, str) for item in value)
        ):
            raise ControlProtocolError("invalid_payload_field")
        if key == "error_row_indices" and (
            not isinstance(value, list)
            or any(
                not isinstance(item, int) or isinstance(item, bool) or item < 0
                for item in value
            )
        ):
            raise ControlProtocolError("invalid_payload_field")
        if key == "handoff_id":
            if (
                not isinstance(value, str)
                or not (1 <= len(value) <= 64)
                or any(not (0x21 <= ord(ch) <= 0x7E) for ch in value)
            ):
                raise ControlProtocolError("invalid_payload_field")
        if key in {"destination", "return_destination"} and value is not None:
            if (
                not isinstance(value, str)
                or not (1 <= len(value) <= 64)
                or not all(
                    ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in {"_", "-"}
                    for ch in value
                )
            ):
                raise ControlProtocolError("invalid_payload_field")
        if key == "late_keys":
            if (
                not isinstance(value, list)
                or len(value) > 64
                or any(
                    not isinstance(item, str)
                    or not (1 <= len(item) <= 32)
                    or any(not (0x20 <= ord(ch) <= 0x7E) for ch in item)
                    for item in value
                )
            ):
                raise ControlProtocolError("invalid_payload_field")


@dataclass(frozen=True, slots=True)
class ControlMessage:
    """One strictly decoded protocol envelope."""

    version: int
    message_type: str
    request_id: str
    deadline_ms: int | None
    payload: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != CONTROL_PROTOCOL_VERSION:
            raise ControlProtocolError("unsupported_version")
        if (
            not isinstance(self.message_type, str)
            or self.message_type not in _MESSAGE_FIELDS
        ):
            raise ControlProtocolError("unsupported_type")
        _identifier(self.request_id, "request_id")
        if self.deadline_ms is not None and (
            not isinstance(self.deadline_ms, int)
            or isinstance(self.deadline_ms, bool)
            or self.deadline_ms <= 0
        ):
            raise ControlProtocolError("invalid_deadline")
        object.__setattr__(
            self, "payload", _validate_payload(self.message_type, self.payload)
        )


def encode_control_frame(message: ControlMessage) -> bytes:
    """Encode one message with a four-byte network-order length prefix."""

    if not isinstance(message, ControlMessage):
        raise TypeError("message must be a ControlMessage")
    body = json.dumps(
        {
            "version": message.version,
            "type": message.message_type,
            "request_id": message.request_id,
            "deadline_ms": message.deadline_ms,
            "payload": dict(message.payload),
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if len(body) > MAX_CONTROL_FRAME_BYTES:
        raise ControlProtocolError("frame_too_large")
    return struct.pack(">I", len(body)) + body


def decode_control_frame(body: bytes) -> ControlMessage:
    """Decode and strictly validate one frame body."""

    if not isinstance(body, bytes):
        raise TypeError("body must be bytes")
    if len(body) > MAX_CONTROL_FRAME_BYTES:
        raise ControlProtocolError("frame_too_large")
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
        raise ControlProtocolError("invalid_json") from None
    if not isinstance(value, dict):
        raise ControlProtocolError("invalid_envelope")
    if set(value) - _ENVELOPE_FIELDS:
        raise ControlProtocolError("unknown_field")
    if set(value) != _ENVELOPE_FIELDS:
        raise ControlProtocolError("missing_field")
    return ControlMessage(
        version=value["version"],
        message_type=value["type"],
        request_id=value["request_id"],
        deadline_ms=value["deadline_ms"],
        payload=value["payload"],
    )


async def _read_message(reader: asyncio.StreamReader) -> ControlMessage:
    try:
        header = await reader.readexactly(4)
        size = struct.unpack(">I", header)[0]
        if size > MAX_CONTROL_FRAME_BYTES:
            raise ControlProtocolError("frame_too_large")
        return decode_control_frame(await reader.readexactly(size))
    except asyncio.IncompleteReadError:
        raise ControlProtocolError("connection_closed") from None


async def _write_message(
    writer: asyncio.StreamWriter,
    lock: asyncio.Lock,
    message: ControlMessage,
) -> None:
    encoded = encode_control_frame(message)
    async with lock:
        writer.write(encoded)
        try:
            await writer.drain()
        except (ConnectionError, RuntimeError):
            raise ControlProtocolError("connection_closed") from None


@dataclass(frozen=True, slots=True, repr=False)
class ChildControlLaunch:
    """Secret-bearing child spawn data; repr never exposes its values."""

    environment: Mapping[str, str] = field(repr=False)

    def __repr__(self) -> str:
        return "ChildControlLaunch(environment=<redacted>)"


@dataclass(slots=True)
class _PendingReply:
    expected_type: str
    future: asyncio.Future[ControlMessage]


@dataclass(slots=True)
class _ChildState:
    child_id: str
    secret: str = field(repr=False)
    generation: str
    host_events: ConsoleEventBuffer = field(repr=False)
    connected: asyncio.Event = field(default_factory=asyncio.Event)
    writer: asyncio.StreamWriter | None = field(default=None, repr=False)
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    pending: dict[str, _PendingReply] = field(default_factory=dict, repr=False)
    cancelled_ids: OrderedDict[str, None] = field(
        default_factory=OrderedDict, repr=False
    )
    event_cursor: int = 0
    coalesced_events: OrderedDict[str, tuple[int, ControlMessage]] = field(
        default_factory=OrderedDict, repr=False
    )
    coalesced_ready: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    lifecycle_events: deque[ControlMessage] = field(default_factory=deque, repr=False)
    lifecycle_ready: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


class CanvasControlBroker:
    """Parent-owned loopback transport with isolated per-child state."""

    def __init__(
        self,
        *,
        runtime_snapshot_id: str,
        max_pending_requests: int = DEFAULT_MAX_PENDING_REQUESTS,
        max_queued_events: int = DEFAULT_MAX_QUEUED_EVENTS,
    ) -> None:
        if not 1 <= max_pending_requests <= 256:
            raise ValueError("invalid pending-request limit")
        if not 1 <= max_queued_events <= 1024:
            raise ValueError("invalid event-queue limit")
        self._runtime_snapshot_id = _snapshot_identity(runtime_snapshot_id)
        self._server_epoch = uuid4().hex
        self._max_pending_requests = max_pending_requests
        self._max_queued_events = max_queued_events
        self._server: asyncio.AbstractServer | None = None
        self._host = "127.0.0.1"
        self._port: int | None = None
        self._children: dict[str, _ChildState] = {}
        self._connection_tasks: set[asyncio.Task[Any]] = set()

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await asyncio.start_server(
            self._accept_connection,
            host=self._host,
            port=0,
            limit=MAX_CONTROL_FRAME_BYTES + 4,
        )
        socket = self._server.sockets[0]
        address = socket.getsockname()
        if not ipaddress.ip_address(address[0]).is_loopback:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
            raise ControlProtocolError("non_loopback_listener")
        self._port = int(address[1])

    def issue_child(self, child_id: str) -> ChildControlLaunch:
        """Mint a fresh launch secret, revoking any earlier incarnation."""
        from tldw_chatbook.Chat.console_remote_models import ConsoleEventBuffer

        _identifier(child_id, "child_id")
        if self._server is None or self._port is None:
            raise ControlProtocolError("broker_not_started")
        previous = self._children.get(child_id)
        if previous is not None:
            self._revoke_state(previous, "child_restarted")
        state = _ChildState(
            child_id=child_id,
            secret=secrets.token_urlsafe(32),
            generation=uuid4().hex,
            host_events=ConsoleEventBuffer(limit=self._max_queued_events),
        )
        self._children[child_id] = state
        return ChildControlLaunch(
            MappingProxyType(
                {
                    _ENV_HOST: self._host,
                    _ENV_PORT: str(self._port),
                    _ENV_CHILD_ID: child_id,
                    _ENV_SECRET: state.secret,
                    _ENV_VERSION: str(CONTROL_PROTOCOL_VERSION),
                }
            )
        )

    async def revoke_child(self, child_id: str) -> None:
        state = self._children.pop(child_id, None)
        if state is not None:
            self._revoke_state(state, "child_revoked")

    def _revoke_state(self, state: _ChildState, code: str) -> None:
        state.secret = ""
        state.connected.clear()
        state.host_events.close()
        state.coalesced_ready.set()
        for pending in state.pending.values():
            if not pending.future.done():
                pending.future.set_exception(ControlProtocolError(code))
        state.pending.clear()
        state.cancelled_ids.clear()
        if state.writer is not None:
            state.writer.close()
            state.writer = None

    async def wait_connected(self, child_id: str, *, timeout: float) -> None:
        state = self._children.get(child_id)
        if state is None:
            raise ControlProtocolError("unknown_child")
        try:
            await asyncio.wait_for(state.connected.wait(), timeout)
        except TimeoutError:
            raise ControlProtocolError("connection_deadline_exceeded") from None

    async def request(
        self,
        child_id: str,
        message_type: str,
        payload: Mapping[str, Any],
        *,
        timeout: float,
    ) -> ControlMessage:
        if message_type not in _REQUEST_TYPES:
            raise ControlProtocolError("unsupported_request_type")
        if timeout <= 0 or timeout > 300:
            raise ValueError("timeout must be between zero and 300 seconds")
        state = self._children.get(child_id)
        if state is None or state.writer is None or not state.connected.is_set():
            raise ControlProtocolError("child_not_connected")
        if len(state.pending) >= self._max_pending_requests:
            raise ControlProtocolError("backpressure")
        request_id = f"request-{uuid4().hex}"
        deadline_ms = int((time.time() + timeout) * 1000)
        future: asyncio.Future[ControlMessage] = (
            asyncio.get_running_loop().create_future()
        )
        state.pending[request_id] = _PendingReply(_REQUEST_REPLY[message_type], future)
        try:
            await _write_message(
                state.writer,
                state.write_lock,
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    message_type,
                    request_id,
                    deadline_ms,
                    payload,
                ),
            )
        except BaseException:
            state.pending.pop(request_id, None)
            if not future.done():
                future.cancel()
            raise
        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout)
        except TimeoutError:
            await self._cancel_request(state, request_id, future)
            raise ControlProtocolError("deadline_exceeded") from None
        except asyncio.CancelledError:
            await self._cancel_request(state, request_id, future)
            raise

    async def _cancel_request(
        self,
        state: _ChildState,
        request_id: str,
        future: asyncio.Future[ControlMessage],
    ) -> None:
        state.pending.pop(request_id, None)
        state.cancelled_ids[request_id] = None
        state.cancelled_ids.move_to_end(request_id)
        while len(state.cancelled_ids) > self._max_pending_requests * 4:
            state.cancelled_ids.popitem(last=False)
        if not future.done():
            future.cancel()
        if state.writer is not None:
            try:
                await _write_message(
                    state.writer,
                    state.write_lock,
                    ControlMessage(
                        CONTROL_PROTOCOL_VERSION,
                        "control.cancel",
                        f"cancel-{uuid4().hex}",
                        None,
                        {"request_id": request_id},
                    ),
                )
            except ControlProtocolError:
                pass

    async def next_event(self, child_id: str, *, timeout: float) -> ControlMessage:
        state = self._children.get(child_id)
        if state is None:
            raise ControlProtocolError("unknown_child")

        async def observe() -> ControlMessage:
            while True:
                if state.lifecycle_events:
                    lifecycle_msg = state.lifecycle_events.popleft()
                    if not state.lifecycle_events:
                        state.lifecycle_ready.clear()
                    return lifecycle_msg
                batch = state.host_events.read(state.event_cursor)
                has_host_work = (
                    (batch.reset_required and batch.sequence > state.event_cursor)
                    or bool(batch.events)
                )
                if state.coalesced_events:
                    first_key, (anchor, coalesced) = next(
                        iter(state.coalesced_events.items())
                    )
                    if state.event_cursor >= anchor or not has_host_work:
                        del state.coalesced_events[first_key]
                        if not state.coalesced_events:
                            state.coalesced_ready.clear()
                        return coalesced
                if batch.reset_required and batch.sequence > state.event_cursor:
                    state.event_cursor = batch.sequence
                    return ControlMessage(
                        CONTROL_PROTOCOL_VERSION,
                        "console.changed",
                        f"event-{uuid4().hex}",
                        None,
                        {"sequence": batch.sequence, "reset_required": True},
                    )
                if batch.events:
                    event = batch.events[0]
                    state.event_cursor = event["sequence"]
                    return ControlMessage(
                        CONTROL_PROTOCOL_VERSION,
                        event["kind"],
                        f"event-{uuid4().hex}",
                        None,
                        event["payload"],
                    )
                if state.host_events.closed:
                    raise ControlProtocolError("connection_closed")
                state.coalesced_ready.clear()
                state.lifecycle_ready.clear()
                host_wait = asyncio.create_task(
                    state.host_events.wait_changed(state.event_cursor)
                )
                coalesced_wait = asyncio.create_task(state.coalesced_ready.wait())
                lifecycle_wait = asyncio.create_task(state.lifecycle_ready.wait())
                try:
                    _done, pending = await asyncio.wait(
                        {host_wait, coalesced_wait, lifecycle_wait},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for task in (host_wait, coalesced_wait, lifecycle_wait):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(
                        host_wait,
                        coalesced_wait,
                        lifecycle_wait,
                        return_exceptions=True,
                    )

        return await asyncio.wait_for(observe(), timeout)

    def console_events(self, child_id: str) -> ConsoleEventBuffer:
        """Observe lifecycle-owned state installed before child publication."""
        state = self._children.get(child_id)
        if state is None:
            raise ControlProtocolError("unknown_child")
        return state.host_events

    def console_identity(self, child_id: str) -> ConsoleHostIdentity:
        """Return routing identity; replacing a child always mints a new Console."""
        from tldw_chatbook.Chat.console_remote_models import ConsoleHostIdentity

        state = self._children.get(child_id)
        if state is None:
            raise ControlProtocolError("unknown_child")
        return ConsoleHostIdentity(
            server_epoch=self._server_epoch, console_id=state.generation
        )

    async def _accept_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._connection_tasks.add(task)
        try:
            peer = writer.get_extra_info("peername")
            if not peer or not ipaddress.ip_address(peer[0]).is_loopback:
                raise ControlProtocolError("non_loopback_peer")
            auth = await asyncio.wait_for(_read_message(reader), timeout=2)
            if auth.message_type != "auth.request":
                raise ControlProtocolError("authentication_required")
            child_id = auth.payload["child_id"]
            supplied = auth.payload["secret"]
            state = self._children.get(child_id) if isinstance(child_id, str) else None
            supplied_bytes = _secret_bytes(supplied)
            expected_bytes = _secret_bytes(state.secret) if state is not None else None
            if (
                state is None
                or supplied_bytes is None
                or expected_bytes is None
                or not hmac.compare_digest(expected_bytes, supplied_bytes)
                or state.writer is not None
            ):
                raise ControlProtocolError("authentication_failed")
            if auth.payload["runtime_snapshot_id"] != self._runtime_snapshot_id:
                raise ControlProtocolError("runtime_snapshot_mismatch")
            # A launch capability authenticates exactly one connection. A
            # reconnect requires AppService to mint a fresh incarnation.
            state.secret = ""
            state.writer = writer
            state.connected.set()
            await _write_message(
                writer,
                state.write_lock,
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "auth.response",
                    auth.request_id,
                    None,
                    {
                        "status": "accepted",
                        "host_identity": self.console_identity(child_id).model_dump(),
                    },
                ),
            )
            while True:
                message = await _read_message(reader)
                if (
                    self._children.get(child_id) is not state
                    or state.writer is not writer
                ):
                    raise ControlProtocolError("child_revoked")
                if message.message_type in _CHILD_EVENT_TYPES:
                    if message.message_type in _LIFECYCLE_EVENT_TYPES:
                        while len(state.lifecycle_events) >= self._max_queued_events:
                            state.lifecycle_events.popleft()
                        state.lifecycle_events.append(message)
                        state.lifecycle_ready.set()
                        continue
                    if message.message_type in _COALESCABLE_EVENT_TYPES:
                        existing = state.coalesced_events.get(message.message_type)
                        anchor = (
                            existing[0]
                            if existing is not None
                            else state.host_events.sequence
                        )
                        state.coalesced_events[message.message_type] = (
                            anchor,
                            message,
                        )
                        state.coalesced_ready.set()
                        continue
                    if message.message_type == "console.changed":
                        sequence = state.host_events.publish_coalesced(
                            message.message_type,
                            dict(message.payload),
                            coalesce_key=("console.changed",),
                        )
                    else:
                        sequence = state.host_events.publish(
                            message.message_type, dict(message.payload)
                        )
                    state.host_events.note_changed(sequence)
                    continue
                if (
                    message.message_type in _RESPONSE_TYPES
                    or message.message_type == "control.error"
                ):
                    pending = state.pending.pop(message.request_id, None)
                    if pending is None:
                        if message.request_id in state.cancelled_ids:
                            state.cancelled_ids.pop(message.request_id, None)
                            continue
                        raise ControlProtocolError("out_of_order_reply")
                    if message.message_type == "control.error":
                        pending.future.set_exception(
                            ControlProtocolError(str(message.payload["code"]))
                        )
                    elif message.message_type != pending.expected_type:
                        pending.future.set_exception(
                            ControlProtocolError("out_of_order_reply")
                        )
                    else:
                        pending.future.set_result(message)
                    continue
                raise ControlProtocolError("unexpected_child_message")
        except (ControlProtocolError, TimeoutError) as error:
            code = (
                error.code
                if isinstance(error, ControlProtocolError)
                else "authentication_failed"
            )
            try:
                await _write_message(
                    writer,
                    asyncio.Lock(),
                    ControlMessage(
                        CONTROL_PROTOCOL_VERSION,
                        "control.error",
                        "request-auth",
                        None,
                        {"code": code},
                    ),
                )
            except ControlProtocolError:
                pass
        finally:
            for state in self._children.values():
                if state.writer is writer:
                    state.writer = None
                    state.connected.clear()
                    state.host_events.close()
                    for pending in state.pending.values():
                        if not pending.future.done():
                            pending.future.set_exception(
                                ControlProtocolError("connection_closed")
                            )
                    state.pending.clear()
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            if task is not None:
                self._connection_tasks.discard(task)

    async def aclose(self) -> None:
        # Children are revoked BEFORE the server's ``wait_closed`` is
        # awaited: every accepted connection's read loop parks in
        # ``_read_message`` until its socket reaches EOF, and
        # ``Server.wait_closed`` does not complete while any connection
        # handler is still running — awaiting it first deadlocked whenever
        # a client had not closed on its own. Closing the listener only
        # stops NEW connections; the revocation below is what closes the
        # authenticated children's server-side writers and unblocks the
        # parked read loops (2c review, real bug).
        if self._server is not None:
            self._server.close()
        for child_id in tuple(self._children):
            await self.revoke_child(child_id)
        if self._server is not None:
            await self._server.wait_closed()
            self._server = None
        tasks = tuple(self._connection_tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


ControlRequestHandler = Callable[[ControlMessage], Awaitable[ControlMessage]]


class CanvasControlClient:
    """Child-side authenticated client that dispatches authority requests."""

    def __init__(
        self,
        environment: Mapping[str, str],
        *,
        runtime_snapshot_id: str,
        handler: ControlRequestHandler | None = None,
        max_active_requests: int = DEFAULT_MAX_PENDING_REQUESTS,
    ) -> None:
        try:
            host = environment[_ENV_HOST]
            port = int(environment[_ENV_PORT])
            child_id = environment[_ENV_CHILD_ID]
            secret = environment[_ENV_SECRET]
            version = int(environment[_ENV_VERSION])
        except (KeyError, TypeError, ValueError):
            raise ControlProtocolError("invalid_spawn_environment") from None
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ControlProtocolError("non_loopback_endpoint")
        except ValueError:
            raise ControlProtocolError("invalid_spawn_environment") from None
        if version != CONTROL_PROTOCOL_VERSION:
            raise ControlProtocolError("unsupported_version")
        _identifier(child_id, "child_id")
        if _secret_bytes(secret) is None:
            raise ControlProtocolError("invalid_spawn_environment")
        if not 1 <= port <= 65535:
            raise ControlProtocolError("invalid_spawn_environment")
        if not 1 <= max_active_requests <= 256:
            raise ValueError("invalid active-request limit")
        self._runtime_snapshot_id = _snapshot_identity(runtime_snapshot_id)
        self._host = host
        self._port = port
        self._child_id = child_id
        self._host_identity = None
        self._secret = secret
        self._handler = handler or self._default_handler
        self._max_active_requests = max_active_requests
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._write_lock = asyncio.Lock()
        self._reader_task: asyncio.Task[None] | None = None
        self._requests: dict[str, asyncio.Task[None]] = {}
        self._disconnected = asyncio.Event()
        self._disconnected.set()

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str],
        *,
        runtime_snapshot_id: str,
        handler: ControlRequestHandler | None = None,
    ) -> CanvasControlClient | None:
        """Return no client outside textual-serve child processes."""

        present = [
            key in environment
            for key in (_ENV_HOST, _ENV_PORT, _ENV_CHILD_ID, _ENV_SECRET, _ENV_VERSION)
        ]
        if not any(present):
            return None
        if not all(present):
            raise ControlProtocolError("invalid_spawn_environment")
        return cls(
            environment, runtime_snapshot_id=runtime_snapshot_id, handler=handler
        )

    @property
    def host_identity(self) -> ConsoleHostIdentity:
        """Read the immutable parent-issued identity only after authentication."""
        if self._host_identity is None:
            raise ControlProtocolError("authentication_required")
        return self._host_identity

    @property
    def child_id(self) -> str:
        """Return the non-secret AppService identity bound at spawn."""

        return self._child_id

    async def start(self) -> None:
        if self._reader_task is not None:
            return
        self._reader, self._writer = await asyncio.open_connection(
            self._host, self._port, limit=MAX_CONTROL_FRAME_BYTES + 4
        )
        auth_id = f"auth-{uuid4().hex}"
        await _write_message(
            self._writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "auth.request",
                auth_id,
                None,
                {
                    "child_id": self._child_id,
                    "secret": self._secret,
                    "runtime_snapshot_id": self._runtime_snapshot_id,
                },
            ),
        )
        try:
            response = await asyncio.wait_for(_read_message(self._reader), timeout=2)
        except ControlProtocolError as error:
            await self._close_writer()
            if error.code == "connection_closed":
                raise ControlProtocolError("authentication_failed") from None
            raise
        if response.message_type == "control.error":
            await self._close_writer()
            raise ControlProtocolError(str(response.payload["code"]))
        if (
            response.message_type != "auth.response"
            or response.request_id != auth_id
            or response.payload.get("status") != "accepted"
        ):
            await self._close_writer()
            raise ControlProtocolError("authentication_failed")
        from tldw_chatbook.Chat.console_remote_models import ConsoleHostIdentity

        self._host_identity = ConsoleHostIdentity.model_validate(
            response.payload["host_identity"]
        )
        self._secret = ""
        self._disconnected.clear()
        self._reader_task = asyncio.create_task(
            self._read_loop(), name=f"canvas-control-{self._child_id}"
        )

    async def send_event(self, payload: Mapping[str, Any]) -> None:
        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        event_id = payload.get("event_id")
        request_id = (
            f"event-{event_id}" if isinstance(event_id, str) else f"event-{uuid4().hex}"
        )
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "canvas.events",
                request_id,
                None,
                payload,
            ),
        )

    async def send_relay_event(
        self, message_type: str, payload: Mapping[str, Any]
    ) -> None:
        """Push one ADR-236 relay event to the parent over this connection.

        Mirrors :meth:`send_event` (authenticated connection reuse, frame
        limits) for the ``relay.*`` child→parent event kinds; payload
        validation rides ``ControlMessage``'s constructor exactly as there.
        """

        if message_type not in _RELAY_EVENT_TYPES:
            raise ControlProtocolError("unsupported_relay_type")
        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                message_type,
                f"relay-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_logs_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``logs.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "logs.changed",
                f"logs-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_home_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``home.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "home.changed",
                f"home-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_acp_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``acp.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "acp.changed",
                f"acp-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_plugins_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``plugins.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "plugins.changed",
                f"plugins-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_kanban_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``kanban.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "kanban.changed",
                f"kanban-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_schedules_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``schedules.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "schedules.changed",
                f"schedules-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_workflows_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``workflows.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "workflows.changed",
                f"workflows-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_calendar_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``calendar.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "calendar.changed",
                f"calendar-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_watchlists_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``watchlists.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "watchlists.changed",
                f"watchlists-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def send_writing_changed_event(self, payload: Mapping[str, Any]) -> None:
        """Push one content-free ``writing.changed`` notification over this connection."""

        writer = self._writer
        if (
            writer is None
            or self._reader_task is None
            or self._reader_task.done()
            or self._disconnected.is_set()
        ):
            raise ControlProtocolError("client_not_connected")
        await _write_message(
            writer,
            self._write_lock,
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "writing.changed",
                f"writing-{uuid4().hex}",
                None,
                payload,
            ),
        )

    async def wait_disconnected(self, *, timeout: float) -> None:
        """Wait until transport loss is observed by the authoritative child."""

        if timeout <= 0 or timeout > 300:
            raise ValueError("timeout must be between zero and 300 seconds")
        try:
            await asyncio.wait_for(self._disconnected.wait(), timeout)
        except TimeoutError:
            raise ControlProtocolError("connection_deadline_exceeded") from None

    async def _read_loop(self) -> None:
        assert self._reader is not None
        try:
            while True:
                message = await _read_message(self._reader)
                if message.message_type == "control.cancel":
                    request_id = message.payload["request_id"]
                    task = self._requests.get(request_id)
                    if task is not None:
                        task.cancel()
                    continue
                if message.message_type not in _REQUEST_TYPES:
                    raise ControlProtocolError("unexpected_parent_message")
                if len(self._requests) >= self._max_active_requests:
                    await self._send_error(message.request_id, "backpressure")
                    continue
                if message.deadline_ms is None or message.deadline_ms <= int(
                    time.time() * 1000
                ):
                    await self._send_error(message.request_id, "deadline_exceeded")
                    continue
                task = asyncio.create_task(self._dispatch(message))
                self._requests[message.request_id] = task
                task.add_done_callback(
                    lambda _task, request_id=message.request_id: self._requests.pop(
                        request_id, None
                    )
                )
        except (ControlProtocolError, asyncio.CancelledError):
            pass
        finally:
            tasks = tuple(self._requests.values())
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._requests.clear()
            writer = self._writer
            self._writer = None
            self._reader = None
            self._disconnected.set()
            if writer is not None:
                writer.close()

    async def _dispatch(self, message: ControlMessage) -> None:
        try:
            response = await self._handler(message)
            if not isinstance(response, ControlMessage):
                raise ControlProtocolError("invalid_handler_response")
            if response.request_id != message.request_id:
                raise ControlProtocolError("out_of_order_reply")
            assert self._writer is not None
            await _write_message(self._writer, self._write_lock, response)
        except asyncio.CancelledError:
            raise
        except ControlProtocolError as error:
            await self._send_error(message.request_id, error.code)
        except Exception:  # noqa: BLE001 - authority errors cross as bounded codes
            await self._send_error(message.request_id, "operation_failed")

    async def _default_handler(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "health.request":
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "health.response",
                message.request_id,
                None,
                {"status": "ok"},
            )
        if message.message_type == "shutdown.request":
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "shutdown.response",
                message.request_id,
                None,
                {"status": "accepted"},
            )
        raise ControlProtocolError("authority_unavailable")

    async def _send_error(self, request_id: str, code: str) -> None:
        if self._writer is None:
            return
        try:
            await _write_message(
                self._writer,
                self._write_lock,
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "control.error",
                    request_id,
                    None,
                    {"code": _identifier(code, "error_code")},
                ),
            )
        except ControlProtocolError:
            pass

    async def _close_writer(self) -> None:
        if self._writer is not None:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except ConnectionError:
                pass
            self._writer = None

    async def aclose(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            await asyncio.gather(self._reader_task, return_exceptions=True)
            self._reader_task = None
        tasks = tuple(self._requests.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._requests.clear()
        await self._close_writer()
        self._disconnected.set()


__all__ = [
    "CONTROL_PROTOCOL_VERSION",
    "MAX_CONTROL_FRAME_BYTES",
    "MAX_CONTROL_VALUE_BYTES",
    "CanvasControlBroker",
    "CanvasControlClient",
    "ChildControlLaunch",
    "ControlMessage",
    "ControlProtocolError",
    "decode_control_frame",
    "encode_control_frame",
]
