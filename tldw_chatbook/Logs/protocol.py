"""Typed protocol surface and fixture exporter for the Logs destination (ADR-385 Rule 5 Step 2).

Uses ``tldw_chatbook.Canvas.control_protocol`` framing, envelopes, version field,
and bounds directly (ADR-385 Rule 4: no second framing is introduced).

Every read model, command, content-free change event, and host handler in this
module is strictly Textual-free and app-free: the handler drives a
:class:`tldw_chatbook.Utils.logs_service.LogsViewService` directly and validates
every incoming command at the protocol boundary.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    MAX_CONTROL_VALUE_BYTES,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.Utils.logs_service import (
    LEVEL_FILTERS,
    VALID_LEVEL_CHIPS,
    LogRecord,
    LogsCopyPayload,
    LogsViewService,
    LogsViewSnapshot,
    display_message,
    error_row_indices,
    format_header_health,
    format_status_line,
)

#: Version of the Logs destination payload schemas carried inside ControlMessage.
LOGS_PROTOCOL_SCHEMA_VERSION = 1

#: Upper bound on user-supplied filter text accepted across the protocol boundary
#: (measured in Unicode code points).
MAX_LOGS_FILTER_TEXT_CHARS = 1024

#: Byte budget for ``copy_visible`` / ``copy_all`` text carried in one protocol
#: reply frame. Comfortably below ``MAX_CONTROL_VALUE_BYTES`` (~13.3 MiB) so
#: worst-case 10,000-line buffers truncate honestly instead of faulting the frame.
MAX_LOGS_COPY_BYTES = min(8 * 1024 * 1024, MAX_CONTROL_VALUE_BYTES - 1024 * 1024)

#: Per-row and total UTF-8 byte ceilings for rendered lines in ``logs.snapshot.response``
#: so oversized debug dumps never trip ``MAX_CONTROL_FRAME_BYTES``.
MAX_LOGS_RENDERED_LINE_BYTES = 8 * 1024
MAX_LOGS_SNAPSHOT_RENDERED_BYTES = 4 * 1024 * 1024

#: Deterministic positive epoch-ms deadline emitted in request fixtures so golden
#: request fixtures satisfy ``CanvasControlClient``'s positive-deadline requirement.
FIXTURE_REQUEST_DEADLINE_MS = 1_900_000_000_000

#: Valid header health status literals.
VALID_HEADER_STATUSES: frozenset[str] = frozenset({"ready", "error"})

#: Supported Logs command actions.
VALID_LOGS_ACTIONS: frozenset[str] = frozenset(
    {
        "set_level",
        "set_filter",
        "set_paused",
        "toggle_pause",
        "flush_filter",
        "copy_visible",
        "copy_all",
        "report_bug",
    }
)

_EXPECTED_CHIP_KEYS: frozenset[str] = frozenset(
    chip_id for chip_id, _label, _levels in LEVEL_FILTERS
)

_SNAPSHOT_REQUIRED_FIELDS: frozenset[str] = frozenset(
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
)

_COMMAND_RESPONSE_REQUIRED_FIELDS: frozenset[str] = frozenset(
    {"action", "accepted", "revision"}
)
_COMMAND_RESPONSE_OPTIONAL_FIELDS: frozenset[str] = frozenset(
    {"snapshot", "copy", "persisted", "reason"}
)

_CHANGED_EVENT_REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "revision",
        "total_buffered",
        "error_count",
        "paused",
        "pending_while_paused",
    }
)


def _require_non_negative_int(value: Any, error_code: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ControlProtocolError(error_code)
    return value


def _require_bool(value: Any, error_code: str) -> bool:
    if type(value) is not bool:
        raise ControlProtocolError(error_code)
    return value


def _require_str(value: Any, error_code: str) -> str:
    if not isinstance(value, str):
        raise ControlProtocolError(error_code)
    return value


def _validate_mapping_keys(
    payload: Any,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ControlProtocolError("invalid_payload")
    keys = frozenset(payload)
    if required - keys:
        raise ControlProtocolError("missing_payload_field")
    if keys - required - optional:
        raise ControlProtocolError("unknown_payload_field")
    return payload


def _validate_filter_text(value: Any) -> str:
    text = _require_str(value, "invalid_logs_filter_text")
    if len(text) > MAX_LOGS_FILTER_TEXT_CHARS or "\x00" in text:
        raise ControlProtocolError("invalid_logs_filter_text")
    return text


def _validate_level_chip(value: Any) -> str:
    chip = _require_str(value, "invalid_logs_level_chip")
    if chip not in VALID_LEVEL_CHIPS:
        raise ControlProtocolError("invalid_logs_level_chip")
    return chip


def _truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    if max_bytes <= 3:
        return raw[:max_bytes].decode("utf-8", errors="ignore")
    ellipsis = "…"
    budget = max_bytes - len(ellipsis.encode("utf-8"))
    return raw[:budget].decode("utf-8", errors="ignore") + ellipsis


@dataclass(frozen=True, slots=True)
class LogsRenderedLine:
    """One rendered log row carried in :class:`LogsSnapshotResponse`."""

    level: str
    name: str
    message: str
    display: str

    @classmethod
    def from_record(
        cls,
        record: LogRecord,
        *,
        max_line_bytes: int = MAX_LOGS_RENDERED_LINE_BYTES,
    ) -> LogsRenderedLine:
        return cls(
            level=record.level,
            name=record.name,
            message=_truncate_utf8(record.message, max_line_bytes),
            display=_truncate_utf8(display_message(record), max_line_bytes),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "name": self.name,
            "message": self.message,
            "display": self.display,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LogsRenderedLine:
        if not isinstance(data, Mapping):
            raise ControlProtocolError("invalid_payload_field")
        required = frozenset({"level", "name", "message", "display"})
        if frozenset(data) != required:
            raise ControlProtocolError("invalid_payload_field")
        return cls(
            level=_require_str(data["level"], "invalid_payload_field"),
            name=_require_str(data["name"], "invalid_payload_field"),
            message=_require_str(data["message"], "invalid_payload_field"),
            display=_require_str(data["display"], "invalid_payload_field"),
        )


@dataclass(frozen=True, slots=True)
class LogsCopyView:
    """Serialized clipboard copy outcome carried in ``logs.command.response``."""

    ok: bool
    text: str
    count: int
    notice: str

    @classmethod
    def from_copy_payload(
        cls,
        payload: LogsCopyPayload,
        *,
        max_bytes: int = MAX_LOGS_COPY_BYTES,
        entries: Sequence[str] | None = None,
    ) -> LogsCopyView:
        """Convert a service copy payload, trimming oldest entries if over ``max_bytes``."""
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        if not payload.ok or len(payload.text.encode("utf-8")) <= max_bytes:
            return cls(
                ok=payload.ok,
                text=payload.text,
                count=payload.count,
                notice=payload.notice,
            )
        if entries is not None:
            items = list(entries)
            total_items = len(items)
            unit_label = "log entries"
        else:
            items = payload.text.split("\n")
            total_items = len(items)
            unit_label = "log entries" if total_items == payload.count else "log lines"
        kept_reversed: list[str] = []
        used_bytes = 0
        for item in reversed(items):
            item_bytes = len(item.encode("utf-8"))
            sep_bytes = 1 if kept_reversed else 0
            if used_bytes + sep_bytes + item_bytes > max_bytes:
                if not kept_reversed:
                    # Single trailing entry exceeds budget: keep its tail bytes safely.
                    tail = item.encode("utf-8")[-max_bytes:].decode(
                        "utf-8", errors="ignore"
                    )
                    kept_reversed.append(tail)
                break
            kept_reversed.append(item)
            used_bytes += sep_bytes + item_bytes
        kept_reversed.reverse()
        kept_count = len(kept_reversed)
        return cls(
            ok=True,
            text="\n".join(kept_reversed),
            count=kept_count,
            notice=(
                f"Copied most recent {kept_count} of {total_items} {unit_label} "
                f"(trimmed to {max_bytes:,}-byte protocol limit). "
                "Recognized credentials and PII are masked."
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "text": self.text,
            "count": self.count,
            "notice": self.notice,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LogsCopyView:
        if not isinstance(data, Mapping):
            raise ControlProtocolError("invalid_payload_field")
        required = frozenset({"ok", "text", "count", "notice"})
        if frozenset(data) != required:
            raise ControlProtocolError("invalid_payload_field")
        return cls(
            ok=_require_bool(data["ok"], "invalid_payload_field"),
            text=_require_str(data["text"], "invalid_payload_field"),
            count=_require_non_negative_int(data["count"], "invalid_payload_field"),
            notice=_require_str(data["notice"], "invalid_payload_field"),
        )


@dataclass(frozen=True, slots=True)
class LogsSnapshotRequest:
    """Typed payload for ``logs.snapshot.request``."""

    reseed: bool = False

    def __post_init__(self) -> None:
        _require_bool(self.reseed, "invalid_payload_field")

    def to_payload(self) -> dict[str, Any]:
        return {"reseed": self.reseed} if self.reseed else {}

    def to_control_message(
        self, request_id: str, *, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            version=CONTROL_PROTOCOL_VERSION,
            message_type="logs.snapshot.request",
            request_id=request_id,
            deadline_ms=deadline_ms,
            payload=self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LogsSnapshotRequest:
        checked = _validate_mapping_keys(payload, frozenset(), frozenset({"reseed"}))
        reseed = _require_bool(checked.get("reseed", False), "invalid_payload_field")
        return cls(reseed=reseed)

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> LogsSnapshotRequest:
        if message.message_type != "logs.snapshot.request":
            raise ControlProtocolError("unsupported_type")
        return cls.from_payload(message.payload)


@dataclass(frozen=True, slots=True)
class LogsSnapshotResponse:
    """Typed read model for ``logs.snapshot.response``."""

    schema_version: int
    revision: int
    seeded_through: int
    is_empty: bool
    rendered: tuple[LogsRenderedLine, ...]
    rendered_count: int
    visible_total: int
    total_buffered: int
    max_records: int
    level_chip: str
    filter_text: str
    chip_counts: Mapping[str, int]
    paused: bool
    pending_while_paused: int
    status_line: str
    error_count: int
    header_status: str
    header_label: str
    error_row_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.schema_version, int)
            or isinstance(self.schema_version, bool)
            or self.schema_version != LOGS_PROTOCOL_SCHEMA_VERSION
        ):
            raise ControlProtocolError("unsupported_logs_schema_version")
        _require_non_negative_int(self.revision, "invalid_payload_field")
        _require_non_negative_int(self.seeded_through, "invalid_payload_field")
        _require_bool(self.is_empty, "invalid_payload_field")
        _require_non_negative_int(self.rendered_count, "invalid_payload_field")
        _require_non_negative_int(self.visible_total, "invalid_payload_field")
        _require_non_negative_int(self.total_buffered, "invalid_payload_field")
        _require_non_negative_int(self.max_records, "invalid_payload_field")
        _validate_level_chip(self.level_chip)
        _validate_filter_text(self.filter_text)
        _require_bool(self.paused, "invalid_payload_field")
        _require_non_negative_int(self.pending_while_paused, "invalid_payload_field")
        _require_str(self.status_line, "invalid_payload_field")
        _require_non_negative_int(self.error_count, "invalid_payload_field")
        header_status = _require_str(self.header_status, "invalid_payload_field")
        if header_status not in VALID_HEADER_STATUSES:
            raise ControlProtocolError("invalid_payload_field")
        _require_str(self.header_label, "invalid_payload_field")
        if not isinstance(self.chip_counts, Mapping):
            raise ControlProtocolError("invalid_payload_field")
        if frozenset(self.chip_counts) != _EXPECTED_CHIP_KEYS:
            raise ControlProtocolError("invalid_payload_field")
        for count in self.chip_counts.values():
            _require_non_negative_int(count, "invalid_payload_field")
        if self.rendered_count != len(self.rendered):
            raise ControlProtocolError("invalid_payload_field")
        if self.visible_total < self.rendered_count:
            raise ControlProtocolError("invalid_payload_field")
        if self.visible_total > self.total_buffered:
            raise ControlProtocolError("invalid_payload_field")
        if self.chip_counts["all"] != self.total_buffered:
            raise ControlProtocolError("invalid_payload_field")
        if not (
            self.chip_counts["error"]
            <= self.chip_counts["warning"]
            <= self.chip_counts["info"]
            <= self.chip_counts["all"]
        ):
            raise ControlProtocolError("invalid_payload_field")
        if self.is_empty != (self.total_buffered == 0):
            raise ControlProtocolError("invalid_payload_field")
        if self.error_count != self.chip_counts["error"]:
            raise ControlProtocolError("invalid_payload_field")
        prev_idx = -1
        for idx in self.error_row_indices:
            _require_non_negative_int(idx, "invalid_payload_field")
            if idx >= self.rendered_count or idx <= prev_idx:
                raise ControlProtocolError("invalid_payload_field")
            prev_idx = idx

    @classmethod
    def from_service_snapshot(
        cls,
        snapshot: LogsViewSnapshot,
        *,
        revision: int,
        seeded_through: int,
        max_records: int,
        error_indices: list[int],
        max_rendered_bytes: int = MAX_LOGS_SNAPSHOT_RENDERED_BYTES,
    ) -> LogsSnapshotResponse:
        all_lines = [
            LogsRenderedLine.from_record(record) for record in snapshot.rendered
        ]
        kept_reversed: list[LogsRenderedLine] = []
        used_bytes = 0
        for line in reversed(all_lines):
            row_bytes = (
                len(line.level.encode("utf-8"))
                + len(line.name.encode("utf-8"))
                + len(line.message.encode("utf-8"))
                + len(line.display.encode("utf-8"))
                + 64
            )
            if used_bytes + row_bytes > max_rendered_bytes and kept_reversed:
                break
            kept_reversed.append(line)
            used_bytes += row_bytes
        kept_reversed.reverse()
        rendered = tuple(kept_reversed)
        dropped = len(all_lines) - len(rendered)
        if dropped > 0:
            adjusted_indices = tuple(
                idx - dropped for idx in error_indices if idx >= dropped
            )
            status_line = format_status_line(
                shown=len(rendered),
                total=snapshot.total_buffered,
                visible_total=snapshot.visible_total,
                paused=snapshot.paused,
                pending_while_paused=snapshot.pending_while_paused,
                max_records=max_records,
            )
        else:
            adjusted_indices = tuple(error_indices)
            status_line = snapshot.status_line
        return cls(
            schema_version=LOGS_PROTOCOL_SCHEMA_VERSION,
            revision=revision,
            seeded_through=seeded_through,
            is_empty=snapshot.is_empty,
            rendered=rendered,
            rendered_count=len(rendered),
            visible_total=snapshot.visible_total,
            total_buffered=snapshot.total_buffered,
            max_records=max_records,
            level_chip=snapshot.level_chip,
            filter_text=snapshot.filter_text,
            chip_counts=dict(snapshot.chip_counts),
            paused=snapshot.paused,
            pending_while_paused=snapshot.pending_while_paused,
            status_line=status_line,
            error_count=snapshot.error_count,
            header_status=snapshot.header_status,
            header_label=snapshot.header_label,
            error_row_indices=adjusted_indices,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "seeded_through": self.seeded_through,
            "is_empty": self.is_empty,
            "rendered": [line.to_dict() for line in self.rendered],
            "rendered_count": self.rendered_count,
            "visible_total": self.visible_total,
            "total_buffered": self.total_buffered,
            "max_records": self.max_records,
            "level_chip": self.level_chip,
            "filter_text": self.filter_text,
            "chip_counts": {
                key: int(self.chip_counts[key]) for key in sorted(self.chip_counts)
            },
            "paused": self.paused,
            "pending_while_paused": self.pending_while_paused,
            "status_line": self.status_line,
            "error_count": self.error_count,
            "header_status": self.header_status,
            "header_label": self.header_label,
            "error_row_indices": list(self.error_row_indices),
        }

    def to_control_message(
        self, request_id: str, *, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            version=CONTROL_PROTOCOL_VERSION,
            message_type="logs.snapshot.response",
            request_id=request_id,
            deadline_ms=deadline_ms,
            payload=self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LogsSnapshotResponse:
        checked = _validate_mapping_keys(payload, _SNAPSHOT_REQUIRED_FIELDS)
        rendered_raw = checked["rendered"]
        if not isinstance(rendered_raw, list):
            raise ControlProtocolError("invalid_payload_field")
        chip_counts_raw = checked["chip_counts"]
        if not isinstance(chip_counts_raw, Mapping):
            raise ControlProtocolError("invalid_payload_field")
        indices_raw = checked["error_row_indices"]
        if not isinstance(indices_raw, list):
            raise ControlProtocolError("invalid_payload_field")
        return cls(
            schema_version=checked["schema_version"],
            revision=checked["revision"],
            seeded_through=checked["seeded_through"],
            is_empty=checked["is_empty"],
            rendered=tuple(LogsRenderedLine.from_dict(item) for item in rendered_raw),
            rendered_count=checked["rendered_count"],
            visible_total=checked["visible_total"],
            total_buffered=checked["total_buffered"],
            max_records=checked["max_records"],
            level_chip=checked["level_chip"],
            filter_text=checked["filter_text"],
            chip_counts=dict(chip_counts_raw),
            paused=checked["paused"],
            pending_while_paused=checked["pending_while_paused"],
            status_line=checked["status_line"],
            error_count=checked["error_count"],
            header_status=checked["header_status"],
            header_label=checked["header_label"],
            error_row_indices=tuple(indices_raw),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> LogsSnapshotResponse:
        if message.message_type != "logs.snapshot.response":
            raise ControlProtocolError("unsupported_type")
        return cls.from_payload(message.payload)


@dataclass(frozen=True, slots=True)
class LogsCommandRequest:
    """Strictly validated payload for ``logs.command.request``."""

    action: str
    level_chip: str | None = None
    filter_text: str | None = None
    paused: bool | None = None
    persist: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action, str) or self.action not in VALID_LOGS_ACTIONS:
            raise ControlProtocolError("invalid_logs_action")
        if self.action == "set_level":
            _validate_level_chip(self.level_chip)
            if self.filter_text is not None or self.paused is not None:
                raise ControlProtocolError("unexpected_command_field")
            if self.persist is not None:
                _require_bool(self.persist, "invalid_payload_field")
        elif self.action == "set_filter":
            _validate_filter_text(self.filter_text)
            if self.level_chip is not None or self.paused is not None:
                raise ControlProtocolError("unexpected_command_field")
            if self.persist is not None:
                _require_bool(self.persist, "invalid_payload_field")
        elif self.action == "set_paused":
            _require_bool(self.paused, "invalid_payload_field")
            if (
                self.level_chip is not None
                or self.filter_text is not None
                or self.persist is not None
            ):
                raise ControlProtocolError("unexpected_command_field")
        else:
            if (
                self.level_chip is not None
                or self.filter_text is not None
                or self.paused is not None
                or self.persist is not None
            ):
                raise ControlProtocolError("unexpected_command_field")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": self.action}
        if self.level_chip is not None:
            payload["level_chip"] = self.level_chip
        if self.filter_text is not None:
            payload["filter_text"] = self.filter_text
        if self.paused is not None:
            payload["paused"] = self.paused
        if self.persist is not None:
            payload["persist"] = self.persist
        return payload

    def to_control_message(
        self, request_id: str, *, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            version=CONTROL_PROTOCOL_VERSION,
            message_type="logs.command.request",
            request_id=request_id,
            deadline_ms=deadline_ms,
            payload=self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LogsCommandRequest:
        optional = frozenset({"level_chip", "filter_text", "paused", "persist"})
        checked = _validate_mapping_keys(payload, frozenset({"action"}), optional)
        for key in optional:
            if key in checked and checked[key] is None:
                raise ControlProtocolError("invalid_payload_field")
        return cls(
            action=checked["action"],
            level_chip=checked.get("level_chip"),
            filter_text=checked.get("filter_text"),
            paused=checked.get("paused"),
            persist=checked.get("persist"),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> LogsCommandRequest:
        if message.message_type != "logs.command.request":
            raise ControlProtocolError("unsupported_type")
        return cls.from_payload(message.payload)


@dataclass(frozen=True, slots=True)
class LogsCommandResponse:
    """Typed reply payload for ``logs.command.response``."""

    action: str
    accepted: bool
    revision: int
    snapshot: LogsSnapshotResponse | None = None
    copy: LogsCopyView | None = None
    persisted: bool | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action, str) or self.action not in VALID_LOGS_ACTIONS:
            raise ControlProtocolError("invalid_logs_action")
        _require_bool(self.accepted, "invalid_payload_field")
        _require_non_negative_int(self.revision, "invalid_payload_field")
        if self.snapshot is not None and not isinstance(
            self.snapshot, LogsSnapshotResponse
        ):
            raise ControlProtocolError("invalid_payload_field")
        if self.copy is not None and not isinstance(self.copy, LogsCopyView):
            raise ControlProtocolError("invalid_payload_field")
        if self.persisted is not None:
            _require_bool(self.persisted, "invalid_payload_field")
        if self.reason is not None:
            _require_str(self.reason, "invalid_payload_field")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": self.action,
            "accepted": self.accepted,
            "revision": self.revision,
        }
        if self.snapshot is not None:
            payload["snapshot"] = self.snapshot.to_payload()
        if self.copy is not None:
            payload["copy"] = self.copy.to_dict()
        if self.persisted is not None:
            payload["persisted"] = self.persisted
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    def to_control_message(
        self, request_id: str, *, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            version=CONTROL_PROTOCOL_VERSION,
            message_type="logs.command.response",
            request_id=request_id,
            deadline_ms=deadline_ms,
            payload=self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LogsCommandResponse:
        checked = _validate_mapping_keys(
            payload,
            _COMMAND_RESPONSE_REQUIRED_FIELDS,
            _COMMAND_RESPONSE_OPTIONAL_FIELDS,
        )
        for key in _COMMAND_RESPONSE_OPTIONAL_FIELDS:
            if key in checked and checked[key] is None:
                raise ControlProtocolError("invalid_payload_field")
        snap_raw = checked.get("snapshot")
        copy_raw = checked.get("copy")
        return cls(
            action=checked["action"],
            accepted=checked["accepted"],
            revision=checked["revision"],
            snapshot=(
                LogsSnapshotResponse.from_payload(snap_raw)
                if snap_raw is not None
                else None
            ),
            copy=LogsCopyView.from_dict(copy_raw) if copy_raw is not None else None,
            persisted=checked.get("persisted"),
            reason=checked.get("reason"),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> LogsCommandResponse:
        if message.message_type != "logs.command.response":
            raise ControlProtocolError("unsupported_type")
        return cls.from_payload(message.payload)


@dataclass(frozen=True, slots=True)
class LogsChangedEvent:
    """Content-free push event payload for ``logs.changed`` (ADR-385 Rule 4)."""

    revision: int
    total_buffered: int
    error_count: int
    paused: bool
    pending_while_paused: int

    def __post_init__(self) -> None:
        _require_non_negative_int(self.revision, "invalid_payload_field")
        _require_non_negative_int(self.total_buffered, "invalid_payload_field")
        _require_non_negative_int(self.error_count, "invalid_payload_field")
        _require_bool(self.paused, "invalid_payload_field")
        _require_non_negative_int(self.pending_while_paused, "invalid_payload_field")

    def to_payload(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "total_buffered": self.total_buffered,
            "error_count": self.error_count,
            "paused": self.paused,
            "pending_while_paused": self.pending_while_paused,
        }

    def to_control_message(
        self, request_id: str, *, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            version=CONTROL_PROTOCOL_VERSION,
            message_type="logs.changed",
            request_id=request_id,
            deadline_ms=deadline_ms,
            payload=self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LogsChangedEvent:
        checked = _validate_mapping_keys(payload, _CHANGED_EVENT_REQUIRED_FIELDS)
        return cls(
            revision=checked["revision"],
            total_buffered=checked["total_buffered"],
            error_count=checked["error_count"],
            paused=checked["paused"],
            pending_while_paused=checked["pending_while_paused"],
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> LogsChangedEvent:
        if message.message_type != "logs.changed":
            raise ControlProtocolError("unsupported_type")
        return cls.from_payload(message.payload)


class LogsProtocolHandler:
    """App-free host dispatcher binding ``LogsViewService`` to ``ControlMessage`` frames.

    Async transport callers (such as ``CanvasControlClient``) should use
    :meth:`handle_message_async`, which chunks reseed backlog reconstruction
    with event-loop yields (TASK-34966) and dispatches config persistence off
    the event loop via ``asyncio.to_thread`` (TASK-21124).
    """

    def __init__(
        self,
        service: LogsViewService,
        *,
        on_report_bug: Callable[[], bool] | None = None,
        max_copy_bytes: int = MAX_LOGS_COPY_BYTES,
    ) -> None:
        """Create a Logs protocol handler.

        Args:
            service: Host-owned app-free :class:`LogsViewService`.
            on_report_bug: Optional narrow callback to trigger bug reporting;
                returns True when accepted. ``None`` causes ``report_bug``
                commands to return ``accepted=False, reason="bug_report_unavailable"``.
            max_copy_bytes: UTF-8 byte cap for clipboard payloads returned over
                the control channel.
        """
        if type(max_copy_bytes) is not int or max_copy_bytes <= 0:
            raise ValueError("max_copy_bytes must be a positive integer")
        self._service = service
        self._on_report_bug = on_report_bug
        self._max_copy_bytes = max_copy_bytes
        self._revision = 0
        self._async_lock = asyncio.Lock()
        self._paused_records: tuple[LogRecord, ...] | None = (
            tuple(service.records) if service.paused else None
        )

    @property
    def revision(self) -> int:
        """Current monotonic host revision for Logs state."""
        return self._revision

    def _bump_revision(self) -> int:
        self._revision += 1
        return self._revision

    def _sanitize_service_filter_text(self) -> None:
        raw = self._service.filter_text
        if "\x00" in raw or len(raw) > MAX_LOGS_FILTER_TEXT_CHARS:
            cleaned = raw.replace("\x00", "")[:MAX_LOGS_FILTER_TEXT_CHARS]
            self._service.set_filter_text(cleaned)

    def _set_service_paused(self, paused: bool) -> bool:
        was_paused = self._service.paused
        now_paused = self._service.set_paused(paused)
        if not was_paused and now_paused:
            self._paused_records = tuple(self._service.records)
        elif not now_paused:
            self._paused_records = None
        return now_paused

    def _snapshot_response(self) -> LogsSnapshotResponse:
        self._sanitize_service_filter_text()
        if self._service.paused and self._paused_records is not None:
            frozen = self._paused_records
            visible = [
                record for record in frozen if self._service.passes(record)
            ]
            capped = (
                visible[-self._service.max_rendered_lines :]
                if len(visible) > self._service.max_rendered_lines
                else visible
            )
            errors = self._service.error_count()
            header_status, header_label = format_header_health(errors)
            snapshot = LogsViewSnapshot(
                is_empty=not self._service.records,
                rendered=tuple(capped),
                rendered_count=len(capped),
                visible_total=len(visible),
                total_buffered=len(self._service.records),
                level_chip=self._service.level_chip,
                filter_text=self._service.filter_text,
                chip_counts=self._service.chip_counts(),
                paused=True,
                pending_while_paused=self._service.pending_while_paused,
                status_line=format_status_line(
                    shown=len(capped),
                    total=len(self._service.records),
                    visible_total=len(visible),
                    paused=True,
                    pending_while_paused=self._service.pending_while_paused,
                    max_records=self._service.max_records,
                ),
                error_count=errors,
                header_status=header_status,
                header_label=header_label,
            )
            return LogsSnapshotResponse.from_service_snapshot(
                snapshot,
                revision=self._revision,
                seeded_through=self._service.seeded_through,
                max_records=self._service.max_records,
                error_indices=error_row_indices(capped),
            )
        snapshot = self._service.compute_view_snapshot()
        return LogsSnapshotResponse.from_service_snapshot(
            snapshot,
            revision=self._revision,
            seeded_through=self._service.seeded_through,
            max_records=self._service.max_records,
            error_indices=self._service.error_row_indices(),
        )

    def build_changed_event(self) -> LogsChangedEvent:
        """Return the current content-free ``LogsChangedEvent`` summary."""
        return LogsChangedEvent(
            revision=self._revision,
            total_buffered=len(self._service.records),
            error_count=self._service.error_count(),
            paused=self._service.paused,
            pending_while_paused=self._service.pending_while_paused,
        )

    def ingest_record(
        self,
        level: str,
        name: str,
        message: str,
        *,
        sequence: int | None = None,
    ) -> LogsChangedEvent | None:
        """Append one live log record to the host service and emit a changed event.

        When ``sequence`` is supplied and ``sequence <= service.seeded_through``,
        the record was already captured in the most recent seed snapshot and is
        skipped (mirroring ``LogsBufferHandler._display`` dedupe without a UI widget).
        """
        if sequence is not None and sequence <= self._service.seeded_through:
            return None
        self._service.append_record(level, name, message)
        self._bump_revision()
        return self.build_changed_event()

    def _prepare_reseed_backlog(self) -> tuple[tuple[str, str, str], ...]:
        if self._service.persisted_filter_state is None:
            self._service.restore_saved_filter()
        self._sanitize_service_filter_text()
        self._paused_records = None
        backlog, _snap = self._service.seed_from_source(reset=True)
        return backlog

    def handle_snapshot(self, request: LogsSnapshotRequest) -> LogsSnapshotResponse:
        """Serve ``logs.snapshot.request`` synchronously (unit tests & fixture export)."""
        if request.reseed:
            backlog = self._prepare_reseed_backlog()
            if backlog:
                rebuilt = [
                    LogRecord(level, name, msg) for level, name, msg in backlog
                ]
                self._service.prepend_backfill(rebuilt)
            self._bump_revision()
        return self._snapshot_response()

    async def handle_snapshot_async(
        self, request: LogsSnapshotRequest
    ) -> LogsSnapshotResponse:
        """Serve ``logs.snapshot.request`` with chunked backfill yields (TASK-34966)."""
        async with self._async_lock:
            if request.reseed:
                backlog = self._prepare_reseed_backlog()
                if backlog:
                    chunk = max(1, self._service.backfill_chunk_records)
                    rebuilt: list[LogRecord] = []
                    for idx in range(0, len(backlog), chunk):
                        rebuilt.extend(
                            LogRecord(level, name, msg)
                            for level, name, msg in backlog[idx : idx + chunk]
                        )
                        await asyncio.sleep(0)
                    self._service.prepend_backfill(rebuilt)
                self._bump_revision()
            return self._snapshot_response()

    def _apply_command_and_plan_persist(
        self, request: LogsCommandRequest
    ) -> tuple[LogsCommandResponse, dict[str, str] | None]:
        """Mutate in-memory service state and return ``(draft_response, pending_write)``.

        Note: ``set_level`` and ``set_filter`` with persistence enabled write
        both filter keys as one batched snapshot (matching TASK-21124), so a
        dirty ``filter_text`` is persisted together with a level-chip change.
        """
        action = request.action
        if action == "set_level":
            assert request.level_chip is not None
            changed = self._service.set_level_chip(request.level_chip)
            if changed:
                self._service.mark_filter_dirty()
                self._bump_revision()
            should_persist = True if request.persist is None else request.persist
            pending = (
                self._service.take_pending_persist_snapshot()
                if should_persist
                else None
            )
            return (
                LogsCommandResponse(
                    action=action,
                    accepted=True,
                    revision=self._revision,
                    snapshot=self._snapshot_response(),
                    persisted=False,
                ),
                pending,
            )

        if action == "set_filter":
            assert request.filter_text is not None
            if request.filter_text != self._service.filter_text:
                self._service.set_filter_text(request.filter_text)
                self._service.mark_filter_dirty()
                self._bump_revision()
            should_persist = False if request.persist is None else request.persist
            pending = (
                self._service.take_pending_persist_snapshot()
                if should_persist
                else None
            )
            return (
                LogsCommandResponse(
                    action=action,
                    accepted=True,
                    revision=self._revision,
                    snapshot=self._snapshot_response(),
                    persisted=False,
                ),
                pending,
            )

        if action == "set_paused":
            assert request.paused is not None
            if request.paused != self._service.paused:
                self._set_service_paused(request.paused)
                self._bump_revision()
            return (
                LogsCommandResponse(
                    action=action,
                    accepted=True,
                    revision=self._revision,
                    snapshot=self._snapshot_response(),
                ),
                None,
            )

        if action == "toggle_pause":
            self._set_service_paused(not self._service.paused)
            self._bump_revision()
            return (
                LogsCommandResponse(
                    action=action,
                    accepted=True,
                    revision=self._revision,
                    snapshot=self._snapshot_response(),
                ),
                None,
            )

        if action == "flush_filter":
            pending = self._service.take_pending_persist_snapshot()
            return (
                LogsCommandResponse(
                    action=action,
                    accepted=True,
                    revision=self._revision,
                    persisted=False,
                ),
                pending,
            )

        if action == "copy_visible":
            if self._service.paused and self._paused_records is not None:
                visible_entries = [
                    record.message
                    for record in self._paused_records
                    if self._service.passes(record)
                ]
                if not visible_entries:
                    payload = LogsCopyPayload(
                        ok=False,
                        text="",
                        count=0,
                        notice="Nothing to copy — no log lines match the current filter.",
                    )
                else:
                    payload = LogsCopyPayload(
                        ok=True,
                        text="\n".join(visible_entries),
                        count=len(visible_entries),
                        notice=(
                            f"Copied {len(visible_entries)} visible log lines. "
                            "Recognized credentials and PII are masked."
                        ),
                    )
            else:
                visible_entries = [
                    record.message for record in self._service.visible_records()
                ]
                payload = self._service.build_copy_visible()
            copy_view = LogsCopyView.from_copy_payload(
                payload,
                max_bytes=self._max_copy_bytes,
                entries=visible_entries,
            )
            return (
                LogsCommandResponse(
                    action=action,
                    accepted=True,
                    revision=self._revision,
                    copy=copy_view,
                ),
                None,
            )

        if action == "copy_all":
            all_entries = (
                tuple(self._service._read_all_lines())
                if self._service._read_all_lines is not None
                else ()
            )
            if not all_entries:
                all_payload = LogsCopyPayload(
                    ok=False,
                    text="",
                    count=0,
                    notice="Log is empty, nothing to copy.",
                )
            else:
                all_payload = LogsCopyPayload(
                    ok=True,
                    text="\n".join(all_entries),
                    count=len(all_entries),
                    notice=(
                        f"Copied {len(all_entries)} log entries. "
                        "Recognized credentials and PII are masked."
                    ),
                )
            copy_view = LogsCopyView.from_copy_payload(
                all_payload,
                max_bytes=self._max_copy_bytes,
                entries=all_entries,
            )
            return (
                LogsCommandResponse(
                    action=action,
                    accepted=True,
                    revision=self._revision,
                    copy=copy_view,
                ),
                None,
            )

        if action == "report_bug":
            if self._on_report_bug is None:
                return (
                    LogsCommandResponse(
                        action=action,
                        accepted=False,
                        revision=self._revision,
                        reason="bug_report_unavailable",
                    ),
                    None,
                )
            ok = bool(self._on_report_bug())
            return (
                LogsCommandResponse(
                    action=action,
                    accepted=ok,
                    revision=self._revision,
                    reason=None if ok else "bug_report_refused",
                ),
                None,
            )

        raise ControlProtocolError("invalid_logs_action")

    def handle_command(self, request: LogsCommandRequest) -> LogsCommandResponse:
        """Validate and apply one ``logs.command.request`` synchronously."""
        draft, pending = self._apply_command_and_plan_persist(request)
        if pending is None:
            return draft
        persisted = self._service.write_filter_state(pending)
        return LogsCommandResponse(
            action=draft.action,
            accepted=draft.accepted,
            revision=draft.revision,
            snapshot=draft.snapshot,
            copy=draft.copy,
            persisted=persisted,
            reason=draft.reason,
        )

    async def handle_command_async(
        self, request: LogsCommandRequest
    ) -> LogsCommandResponse:
        """Validate and apply one command, offloading config writes via ``to_thread``."""
        async with self._async_lock:
            draft, pending = self._apply_command_and_plan_persist(request)
            if pending is None:
                return draft
            persisted = await asyncio.to_thread(
                self._service.write_filter_state, pending
            )
            return LogsCommandResponse(
                action=draft.action,
                accepted=draft.accepted,
                revision=draft.revision,
                snapshot=draft.snapshot,
                copy=draft.copy,
                persisted=persisted,
                reason=draft.reason,
            )

    def handle_message(self, message: ControlMessage) -> ControlMessage:
        """Dispatch a decoded ``ControlMessage`` synchronously."""
        if message.message_type == "logs.snapshot.request":
            req = LogsSnapshotRequest.from_control_message(message)
            resp = self.handle_snapshot(req)
            return resp.to_control_message(message.request_id)
        if message.message_type == "logs.command.request":
            cmd = LogsCommandRequest.from_control_message(message)
            resp = self.handle_command(cmd)
            return resp.to_control_message(message.request_id)
        raise ControlProtocolError("unsupported_type")

    async def handle_message_async(self, message: ControlMessage) -> ControlMessage:
        """Dispatch a decoded ``ControlMessage`` asynchronously without blocking the loop."""
        if message.message_type == "logs.snapshot.request":
            req = LogsSnapshotRequest.from_control_message(message)
            resp = await self.handle_snapshot_async(req)
            return resp.to_control_message(message.request_id)
        if message.message_type == "logs.command.request":
            cmd = LogsCommandRequest.from_control_message(message)
            resp = await self.handle_command_async(cmd)
            return resp.to_control_message(message.request_id)
        raise ControlProtocolError("unsupported_type")


def _envelope_dict(message: ControlMessage) -> dict[str, Any]:
    """Serialize a ``ControlMessage`` through the canonical wire codec to JSON dict."""
    wire = encode_control_frame(message)
    decoded = decode_control_frame(wire[4:])
    return json.loads(encode_control_frame(decoded)[4:].decode("utf-8"))


def export_logs_protocol_fixtures() -> dict[str, dict[str, Any]]:
    """Generate deterministic canonical JSON fixtures shared by Python and Rust tests.

    Every fixture is produced by driving a real :class:`LogsViewService` and
    :class:`LogsProtocolHandler` through ``encode_control_frame`` /
    ``decode_control_frame`` so fixtures cannot drift from runtime behavior.
    """
    persisted_store: dict[str, str] = {"last_level_chip": "info", "last_filter": ""}

    def _read_setting(_section: str, key: str, default: Any = None) -> Any:
        return persisted_store.get(key, default)

    def _save_settings(updates: dict[str, Any]) -> None:
        persisted_store.update(updates.get("logs", {}))

    sample_records: tuple[tuple[str, str, str], ...] = (
        (
            "DEBUG",
            "tldw.chat.trace",
            "2026-12-23 09:00:00 - tldw.chat.trace - DEBUG - trace detail",
        ),
        (
            "INFO",
            "tldw.app.boot",
            "2026-12-23 09:00:01 - tldw.app.boot - INFO - boot ok",
        ),
        (
            "WARNING",
            "tldw.app.sync",
            "2026-12-23 09:00:02 - tldw.app.sync - WARNING - slow pull",
        ),
        (
            "ERROR",
            "tldw.app.tts",
            "2026-12-23 09:00:03 - tldw.app.tts - ERROR - voice failed",
        ),
    )
    sample_all_lines = tuple(message for _lvl, _name, message in sample_records)
    deadline = FIXTURE_REQUEST_DEADLINE_MS

    fixtures: dict[str, dict[str, Any]] = {}

    # 1. Empty snapshot (before seeding).
    empty_service = LogsViewService(
        read_setting=_read_setting, save_settings=_save_settings
    )
    empty_handler = LogsProtocolHandler(empty_service)
    req_empty = LogsSnapshotRequest(reseed=False).to_control_message(
        "logs-snap-1", deadline_ms=deadline
    )
    fixtures["logs_snapshot_request.json"] = _envelope_dict(req_empty)
    fixtures["logs_snapshot_response_empty.json"] = _envelope_dict(
        empty_handler.handle_message(req_empty)
    )
    fixtures["logs_command_copy_visible_empty_response.json"] = _envelope_dict(
        empty_handler.handle_message(
            LogsCommandRequest(action="copy_visible").to_control_message(
                "logs-cmd-empty-copy", deadline_ms=deadline
            )
        )
    )

    # 2. Populated snapshot via reseed=True.
    live_service = LogsViewService(
        read_buffer_snapshot=lambda: (len(sample_records), sample_records),
        read_all_lines=lambda: sample_all_lines,
        read_setting=_read_setting,
        save_settings=_save_settings,
    )
    handler = LogsProtocolHandler(live_service)
    req_reseed = LogsSnapshotRequest(reseed=True).to_control_message(
        "logs-snap-2", deadline_ms=deadline
    )
    fixtures["logs_snapshot_reseed_request.json"] = _envelope_dict(req_reseed)
    fixtures["logs_snapshot_response_populated.json"] = _envelope_dict(
        handler.handle_message(req_reseed)
    )

    # 3. Command: set_level -> error (persisted=True by default).
    cmd_level = LogsCommandRequest(
        action="set_level", level_chip="error"
    ).to_control_message("logs-cmd-1", deadline_ms=deadline)
    fixtures["logs_command_set_level_request.json"] = _envelope_dict(cmd_level)
    fixtures["logs_command_set_level_response.json"] = _envelope_dict(
        handler.handle_message(cmd_level)
    )

    # 4. Command: set_filter -> "voice" (default persist=False) + explicit persist=True variant.
    cmd_filter = LogsCommandRequest(
        action="set_filter", filter_text="voice"
    ).to_control_message("logs-cmd-2", deadline_ms=deadline)
    fixtures["logs_command_set_filter_request.json"] = _envelope_dict(cmd_filter)
    fixtures["logs_command_set_filter_response.json"] = _envelope_dict(
        handler.handle_message(cmd_filter)
    )

    # 5. Command: flush_filter (persists pending filter_text).
    cmd_flush = LogsCommandRequest(action="flush_filter").to_control_message(
        "logs-cmd-3", deadline_ms=deadline
    )
    fixtures["logs_command_flush_filter_request.json"] = _envelope_dict(cmd_flush)
    fixtures["logs_command_flush_filter_response.json"] = _envelope_dict(
        handler.handle_message(cmd_flush)
    )

    cmd_filter_persist = LogsCommandRequest(
        action="set_filter", filter_text="voice failed", persist=True
    ).to_control_message("logs-cmd-3b", deadline_ms=deadline)
    fixtures["logs_command_set_filter_persist_request.json"] = _envelope_dict(
        cmd_filter_persist
    )
    fixtures["logs_command_set_filter_persist_response.json"] = _envelope_dict(
        handler.handle_message(cmd_filter_persist)
    )

    # 6. Commands: set_paused (idempotent) + toggle_pause, then live record -> logs.changed.
    cmd_set_paused = LogsCommandRequest(
        action="set_paused", paused=True
    ).to_control_message("logs-cmd-4a", deadline_ms=deadline)
    fixtures["logs_command_set_paused_request.json"] = _envelope_dict(cmd_set_paused)
    fixtures["logs_command_set_paused_response.json"] = _envelope_dict(
        handler.handle_message(cmd_set_paused)
    )

    cmd_pause = LogsCommandRequest(action="toggle_pause").to_control_message(
        "logs-cmd-4", deadline_ms=deadline
    )
    fixtures["logs_command_toggle_pause_request.json"] = _envelope_dict(cmd_pause)
    fixtures["logs_command_toggle_pause_response.json"] = _envelope_dict(
        handler.handle_message(cmd_pause)
    )
    changed = handler.ingest_record(
        "CRITICAL",
        "tldw.app.db",
        "2026-12-23 09:00:04 - tldw.app.db - CRITICAL - db locked",
        sequence=5,
    )
    assert changed is not None
    fixtures["logs_changed_event.json"] = _envelope_dict(
        changed.to_control_message("logs-evt-1")
    )

    # 7. Command: copy_visible & copy_all.
    cmd_copy_vis = LogsCommandRequest(action="copy_visible").to_control_message(
        "logs-cmd-5", deadline_ms=deadline
    )
    fixtures["logs_command_copy_visible_request.json"] = _envelope_dict(cmd_copy_vis)
    fixtures["logs_command_copy_visible_response.json"] = _envelope_dict(
        handler.handle_message(cmd_copy_vis)
    )
    cmd_copy_all = LogsCommandRequest(action="copy_all").to_control_message(
        "logs-cmd-6", deadline_ms=deadline
    )
    fixtures["logs_command_copy_all_request.json"] = _envelope_dict(cmd_copy_all)
    fixtures["logs_command_copy_all_response.json"] = _envelope_dict(
        handler.handle_message(cmd_copy_all)
    )

    # 8. Command: report_bug when unavailable vs accepted.
    cmd_bug = LogsCommandRequest(action="report_bug").to_control_message(
        "logs-cmd-7", deadline_ms=deadline
    )
    fixtures["logs_command_report_bug_request.json"] = _envelope_dict(cmd_bug)
    fixtures["logs_command_report_bug_refused_response.json"] = _envelope_dict(
        handler.handle_message(cmd_bug)
    )
    bug_enabled_handler = LogsProtocolHandler(live_service, on_report_bug=lambda: True)
    fixtures["logs_command_report_bug_accepted_response.json"] = _envelope_dict(
        bug_enabled_handler.handle_message(cmd_bug)
    )

    # 9. Canonical control.error reply frame (returned by host on refused commands).
    fixtures["logs_control_error_response.json"] = _envelope_dict(
        ControlMessage(
            version=CONTROL_PROTOCOL_VERSION,
            message_type="control.error",
            request_id="logs-cmd-bad",
            deadline_ms=None,
            payload={"code": "invalid_logs_action"},
        )
    )

    # 10. Capped + paused snapshot fixture (verifies render cap + truncation status).
    capped_service = LogsViewService(
        max_records=100,
        max_rendered_lines=2,
        read_setting=_read_setting,
        save_settings=_save_settings,
    )
    capped_service.set_level_chip("all")
    for idx in range(4):
        lvl = "ERROR" if idx == 3 else "INFO"
        capped_service.append_record(
            lvl,
            "tldw.app.bulk",
            f"2026-12-23 09:01:0{idx} - tldw.app.bulk - {lvl} - line {idx}",
        )
    capped_handler = LogsProtocolHandler(capped_service)
    capped_handler.handle_command(LogsCommandRequest(action="set_paused", paused=True))
    capped_handler.ingest_record(
        "INFO",
        "tldw.app.bulk",
        "2026-12-23 09:01:04 - tldw.app.bulk - INFO - paused line",
    )
    fixtures["logs_snapshot_response_capped_paused.json"] = _envelope_dict(
        capped_handler.handle_message(
            LogsSnapshotRequest(reseed=False).to_control_message(
                "logs-snap-3", deadline_ms=deadline
            )
        )
    )

    # 11. Negative-control invalid command cases (shared by Python & Rust tests).
    fixtures["logs_invalid_commands.json"] = {
        "schema_version": LOGS_PROTOCOL_SCHEMA_VERSION,
        "max_filter_text_chars": MAX_LOGS_FILTER_TEXT_CHARS,
        "cases": [
            {
                "name": "unknown_action",
                "payload": {"action": "delete_everything"},
                "expected_error": "invalid_logs_action",
            },
            {
                "name": "invalid_level_chip",
                "payload": {"action": "set_level", "level_chip": "trace"},
                "expected_error": "invalid_logs_level_chip",
            },
            {
                "name": "set_level_unexpected_filter_text",
                "payload": {
                    "action": "set_level",
                    "level_chip": "error",
                    "filter_text": "nope",
                },
                "expected_error": "unexpected_command_field",
            },
            {
                "name": "set_filter_nul_byte",
                "payload": {"action": "set_filter", "filter_text": "bad\u0000text"},
                "expected_error": "invalid_logs_filter_text",
            },
            {
                "name": "set_filter_too_long_ascii",
                "payload": {
                    "action": "set_filter",
                    "filter_text": "x" * (MAX_LOGS_FILTER_TEXT_CHARS + 1),
                },
                "expected_error": "invalid_logs_filter_text",
            },
            {
                "name": "set_filter_too_long_non_ascii_codepoints",
                "payload": {
                    "action": "set_filter",
                    "filter_text": "é" * (MAX_LOGS_FILTER_TEXT_CHARS + 1),
                },
                "expected_error": "invalid_logs_filter_text",
            },
            {
                "name": "toggle_pause_unexpected_field",
                "payload": {"action": "toggle_pause", "paused": True},
                "expected_error": "unexpected_command_field",
            },
            {
                "name": "set_paused_missing_bool",
                "payload": {"action": "set_paused"},
                "expected_error": "invalid_payload_field",
            },
            {
                "name": "toggle_pause_null_paused",
                "payload": {"action": "toggle_pause", "paused": None},
                "expected_error": "invalid_payload_field",
            },
        ],
    }

    return fixtures


def write_logs_protocol_fixtures(directory: Path) -> list[Path]:
    """Write all canonical Logs protocol fixtures deterministically to ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, data in sorted(export_logs_protocol_fixtures().items()):
        path = directory / filename
        path.write_bytes(
            (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode(
                "utf-8"
            )
        )
        written.append(path)
    return written


__all__ = [
    "FIXTURE_REQUEST_DEADLINE_MS",
    "LOGS_PROTOCOL_SCHEMA_VERSION",
    "MAX_LOGS_COPY_BYTES",
    "MAX_LOGS_FILTER_TEXT_CHARS",
    "MAX_LOGS_RENDERED_LINE_BYTES",
    "MAX_LOGS_SNAPSHOT_RENDERED_BYTES",
    "VALID_HEADER_STATUSES",
    "VALID_LOGS_ACTIONS",
    "LogsChangedEvent",
    "LogsCommandRequest",
    "LogsCommandResponse",
    "LogsCopyView",
    "LogsProtocolHandler",
    "LogsRenderedLine",
    "LogsSnapshotRequest",
    "LogsSnapshotResponse",
    "export_logs_protocol_fixtures",
    "write_logs_protocol_fixtures",
]


if __name__ == "__main__":
    default_dir = (
        Path(__file__).resolve().parents[2]
        / "Tests"
        / "fixtures"
        / "protocol"
        / "logs"
    )
    paths = write_logs_protocol_fixtures(default_dir)
    print(f"Wrote {len(paths)} Logs protocol fixtures to {default_dir}")
