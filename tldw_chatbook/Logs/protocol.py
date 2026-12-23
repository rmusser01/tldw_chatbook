"""Typed protocol surface and fixture exporter for the Logs destination (ADR-385 Rule 5 Step 2).

Uses ``tldw_chatbook.Canvas.control_protocol`` framing, envelopes, version field,
and bounds directly (ADR-385 Rule 4: no second framing is introduced).

Every read model, command, content-free change event, and host handler in this
module is strictly Textual-free and app-free: the handler drives a
:class:`tldw_chatbook.Utils.logs_service.LogsViewService` directly and validates
every incoming command at the protocol boundary.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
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
)

#: Version of the Logs destination payload schemas carried inside ControlMessage.
LOGS_PROTOCOL_SCHEMA_VERSION = 1

#: Upper bound on user-supplied filter text accepted across the protocol boundary.
MAX_LOGS_FILTER_TEXT_CHARS = 1024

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


@dataclass(frozen=True, slots=True)
class LogsRenderedLine:
    """One rendered log row carried in :class:`LogsSnapshotResponse`."""

    level: str
    name: str
    message: str
    display: str

    @classmethod
    def from_record(cls, record: LogRecord) -> LogsRenderedLine:
        return cls(
            level=record.level,
            name=record.name,
            message=record.message,
            display=display_message(record),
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
    def from_copy_payload(cls, payload: LogsCopyPayload) -> LogsCopyView:
        return cls(
            ok=payload.ok,
            text=payload.text,
            count=payload.count,
            notice=payload.notice,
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
        if not isinstance(payload, Mapping):
            raise ControlProtocolError("invalid_payload")
        if frozenset(payload) - {"reseed"}:
            raise ControlProtocolError("unknown_payload_field")
        reseed = _require_bool(payload.get("reseed", False), "invalid_payload_field")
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
        if self.header_status not in VALID_HEADER_STATUSES:
            raise ControlProtocolError("invalid_payload_field")
        _require_str(self.header_label, "invalid_payload_field")
        if frozenset(self.chip_counts) != _EXPECTED_CHIP_KEYS:
            raise ControlProtocolError("invalid_payload_field")
        for count in self.chip_counts.values():
            _require_non_negative_int(count, "invalid_payload_field")
        if self.rendered_count != len(self.rendered):
            raise ControlProtocolError("invalid_payload_field")
        for idx in self.error_row_indices:
            _require_non_negative_int(idx, "invalid_payload_field")
            if idx >= self.rendered_count:
                raise ControlProtocolError("invalid_payload_field")

    @classmethod
    def from_service_snapshot(
        cls,
        snapshot: LogsViewSnapshot,
        *,
        revision: int,
        seeded_through: int,
        max_records: int,
        error_indices: list[int],
    ) -> LogsSnapshotResponse:
        return cls(
            schema_version=LOGS_PROTOCOL_SCHEMA_VERSION,
            revision=revision,
            seeded_through=seeded_through,
            is_empty=snapshot.is_empty,
            rendered=tuple(
                LogsRenderedLine.from_record(record) for record in snapshot.rendered
            ),
            rendered_count=snapshot.rendered_count,
            visible_total=snapshot.visible_total,
            total_buffered=snapshot.total_buffered,
            max_records=max_records,
            level_chip=snapshot.level_chip,
            filter_text=snapshot.filter_text,
            chip_counts=dict(snapshot.chip_counts),
            paused=snapshot.paused,
            pending_while_paused=snapshot.pending_while_paused,
            status_line=snapshot.status_line,
            error_count=snapshot.error_count,
            header_status=snapshot.header_status,
            header_label=snapshot.header_label,
            error_row_indices=tuple(error_indices),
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
            "chip_counts": {key: int(self.chip_counts[key]) for key in sorted(self.chip_counts)},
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
        if not isinstance(payload, Mapping):
            raise ControlProtocolError("invalid_payload")
        rendered_raw = payload.get("rendered")
        if not isinstance(rendered_raw, list):
            raise ControlProtocolError("invalid_payload_field")
        chip_counts_raw = payload.get("chip_counts")
        if not isinstance(chip_counts_raw, Mapping):
            raise ControlProtocolError("invalid_payload_field")
        indices_raw = payload.get("error_row_indices")
        if not isinstance(indices_raw, list):
            raise ControlProtocolError("invalid_payload_field")
        return cls(
            schema_version=payload["schema_version"],
            revision=payload["revision"],
            seeded_through=payload["seeded_through"],
            is_empty=payload["is_empty"],
            rendered=tuple(LogsRenderedLine.from_dict(item) for item in rendered_raw),
            rendered_count=payload["rendered_count"],
            visible_total=payload["visible_total"],
            total_buffered=payload["total_buffered"],
            max_records=payload["max_records"],
            level_chip=payload["level_chip"],
            filter_text=payload["filter_text"],
            chip_counts=dict(chip_counts_raw),
            paused=payload["paused"],
            pending_while_paused=payload["pending_while_paused"],
            status_line=payload["status_line"],
            error_count=payload["error_count"],
            header_status=payload["header_status"],
            header_label=payload["header_label"],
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
        if not isinstance(payload, Mapping):
            raise ControlProtocolError("invalid_payload")
        if "action" not in payload:
            raise ControlProtocolError("missing_payload_field")
        allowed = frozenset({"action", "level_chip", "filter_text", "paused", "persist"})
        if frozenset(payload) - allowed:
            raise ControlProtocolError("unknown_payload_field")
        return cls(
            action=payload["action"],
            level_chip=payload.get("level_chip"),
            filter_text=payload.get("filter_text"),
            paused=payload.get("paused"),
            persist=payload.get("persist"),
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
        if not isinstance(payload, Mapping):
            raise ControlProtocolError("invalid_payload")
        snap_raw = payload.get("snapshot")
        copy_raw = payload.get("copy")
        return cls(
            action=payload["action"],
            accepted=payload["accepted"],
            revision=payload["revision"],
            snapshot=(
                LogsSnapshotResponse.from_payload(snap_raw)
                if snap_raw is not None
                else None
            ),
            copy=LogsCopyView.from_dict(copy_raw) if copy_raw is not None else None,
            persisted=payload.get("persisted"),
            reason=payload.get("reason"),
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
        if not isinstance(payload, Mapping):
            raise ControlProtocolError("invalid_payload")
        return cls(
            revision=payload["revision"],
            total_buffered=payload["total_buffered"],
            error_count=payload["error_count"],
            paused=payload["paused"],
            pending_while_paused=payload["pending_while_paused"],
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> LogsChangedEvent:
        if message.message_type != "logs.changed":
            raise ControlProtocolError("unsupported_type")
        return cls.from_payload(message.payload)


class LogsProtocolHandler:
    """App-free host dispatcher binding ``LogsViewService`` to ``ControlMessage`` frames."""

    def __init__(
        self,
        service: LogsViewService,
        *,
        on_report_bug: Callable[[], bool] | None = None,
    ) -> None:
        """Create a Logs protocol handler.

        Args:
            service: Host-owned app-free :class:`LogsViewService`.
            on_report_bug: Optional narrow callback to trigger bug reporting;
                returns True when accepted. ``None`` causes ``report_bug``
                commands to return ``accepted=False, reason="bug_report_unavailable"``.
        """
        self._service = service
        self._on_report_bug = on_report_bug
        self._revision = 0

    @property
    def revision(self) -> int:
        """Current monotonic host revision for Logs state."""
        return self._revision

    def _bump_revision(self) -> int:
        self._revision += 1
        return self._revision

    def _snapshot_response(self) -> LogsSnapshotResponse:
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

    def ingest_record(self, level: str, name: str, message: str) -> LogsChangedEvent:
        """Append one live log record to the host service and emit a changed event."""
        self._service.append_record(level, name, message)
        self._bump_revision()
        return self.build_changed_event()

    def handle_snapshot(self, request: LogsSnapshotRequest) -> LogsSnapshotResponse:
        """Serve ``logs.snapshot.request``, optionally reseeding from the source buffer."""
        if request.reseed:
            if self._service.persisted_filter_state is None:
                self._service.restore_saved_filter()
            backlog, _snap = self._service.seed_from_source(reset=True)
            if backlog:
                rebuilt = [
                    LogRecord(level, name, msg) for level, name, msg in backlog
                ]
                self._service.prepend_backfill(rebuilt)
            self._bump_revision()
        return self._snapshot_response()

    def handle_command(self, request: LogsCommandRequest) -> LogsCommandResponse:
        """Validate and apply one ``logs.command.request`` against the host service."""
        action = request.action
        if action == "set_level":
            assert request.level_chip is not None
            changed = self._service.set_level_chip(request.level_chip)
            if changed:
                self._service.mark_filter_dirty()
                self._bump_revision()
            persisted = False
            should_persist = True if request.persist is None else request.persist
            if should_persist:
                pending = self._service.take_pending_persist_snapshot()
                if pending is not None:
                    persisted = self._service.write_filter_state(pending)
            return LogsCommandResponse(
                action=action,
                accepted=True,
                revision=self._revision,
                snapshot=self._snapshot_response(),
                persisted=persisted,
            )

        if action == "set_filter":
            assert request.filter_text is not None
            if request.filter_text != self._service.filter_text:
                self._service.set_filter_text(request.filter_text)
                self._service.mark_filter_dirty()
                self._bump_revision()
            persisted = False
            should_persist = False if request.persist is None else request.persist
            if should_persist:
                pending = self._service.take_pending_persist_snapshot()
                if pending is not None:
                    persisted = self._service.write_filter_state(pending)
            return LogsCommandResponse(
                action=action,
                accepted=True,
                revision=self._revision,
                snapshot=self._snapshot_response(),
                persisted=persisted,
            )

        if action == "set_paused":
            assert request.paused is not None
            if request.paused != self._service.paused:
                self._service.set_paused(request.paused)
                self._bump_revision()
            return LogsCommandResponse(
                action=action,
                accepted=True,
                revision=self._revision,
                snapshot=self._snapshot_response(),
            )

        if action == "toggle_pause":
            self._service.set_paused(not self._service.paused)
            self._bump_revision()
            return LogsCommandResponse(
                action=action,
                accepted=True,
                revision=self._revision,
                snapshot=self._snapshot_response(),
            )

        if action == "flush_filter":
            pending = self._service.take_pending_persist_snapshot()
            persisted = (
                self._service.write_filter_state(pending)
                if pending is not None
                else False
            )
            return LogsCommandResponse(
                action=action,
                accepted=True,
                revision=self._revision,
                persisted=persisted,
            )

        if action == "copy_visible":
            copy_view = LogsCopyView.from_copy_payload(
                self._service.build_copy_visible()
            )
            return LogsCommandResponse(
                action=action,
                accepted=True,
                revision=self._revision,
                copy=copy_view,
            )

        if action == "copy_all":
            copy_view = LogsCopyView.from_copy_payload(
                self._service.build_copy_all()
            )
            return LogsCommandResponse(
                action=action,
                accepted=True,
                revision=self._revision,
                copy=copy_view,
            )

        if action == "report_bug":
            if self._on_report_bug is None:
                return LogsCommandResponse(
                    action=action,
                    accepted=False,
                    revision=self._revision,
                    reason="bug_report_unavailable",
                )
            ok = bool(self._on_report_bug())
            return LogsCommandResponse(
                action=action,
                accepted=ok,
                revision=self._revision,
                reason=None if ok else "bug_report_refused",
            )

        raise ControlProtocolError("invalid_logs_action")

    def handle_message(self, message: ControlMessage) -> ControlMessage:
        """Dispatch a decoded ``ControlMessage`` and return its typed reply envelope."""
        if message.message_type == "logs.snapshot.request":
            req = LogsSnapshotRequest.from_control_message(message)
            resp = self.handle_snapshot(req)
            return resp.to_control_message(message.request_id)
        if message.message_type == "logs.command.request":
            cmd = LogsCommandRequest.from_control_message(message)
            resp = self.handle_command(cmd)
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

    fixtures: dict[str, dict[str, Any]] = {}

    # 1. Empty snapshot (before seeding).
    empty_service = LogsViewService(
        read_setting=_read_setting, save_settings=_save_settings
    )
    empty_handler = LogsProtocolHandler(empty_service)
    req_empty = LogsSnapshotRequest(reseed=False).to_control_message("logs-snap-1")
    fixtures["logs_snapshot_request.json"] = _envelope_dict(req_empty)
    fixtures["logs_snapshot_response_empty.json"] = _envelope_dict(
        empty_handler.handle_message(req_empty)
    )

    # 2. Populated snapshot via reseed=True.
    live_service = LogsViewService(
        read_buffer_snapshot=lambda: (len(sample_records), sample_records),
        read_all_lines=lambda: sample_all_lines,
        read_setting=_read_setting,
        save_settings=_save_settings,
    )
    handler = LogsProtocolHandler(live_service)
    req_reseed = LogsSnapshotRequest(reseed=True).to_control_message("logs-snap-2")
    fixtures["logs_snapshot_reseed_request.json"] = _envelope_dict(req_reseed)
    fixtures["logs_snapshot_response_populated.json"] = _envelope_dict(
        handler.handle_message(req_reseed)
    )

    # 3. Command: set_level -> error (persisted=True).
    cmd_level = LogsCommandRequest(
        action="set_level", level_chip="error"
    ).to_control_message("logs-cmd-1")
    fixtures["logs_command_set_level_request.json"] = _envelope_dict(cmd_level)
    fixtures["logs_command_set_level_response.json"] = _envelope_dict(
        handler.handle_message(cmd_level)
    )

    # 4. Command: set_filter -> "voice" (default persist=False).
    cmd_filter = LogsCommandRequest(
        action="set_filter", filter_text="voice"
    ).to_control_message("logs-cmd-2")
    fixtures["logs_command_set_filter_request.json"] = _envelope_dict(cmd_filter)
    fixtures["logs_command_set_filter_response.json"] = _envelope_dict(
        handler.handle_message(cmd_filter)
    )

    # 5. Command: flush_filter (persists pending filter_text).
    cmd_flush = LogsCommandRequest(action="flush_filter").to_control_message(
        "logs-cmd-3"
    )
    fixtures["logs_command_flush_filter_request.json"] = _envelope_dict(cmd_flush)
    fixtures["logs_command_flush_filter_response.json"] = _envelope_dict(
        handler.handle_message(cmd_flush)
    )

    # 6. Command: toggle_pause -> paused=True, then live record -> logs.changed.
    cmd_pause = LogsCommandRequest(action="toggle_pause").to_control_message(
        "logs-cmd-4"
    )
    fixtures["logs_command_toggle_pause_request.json"] = _envelope_dict(cmd_pause)
    fixtures["logs_command_toggle_pause_response.json"] = _envelope_dict(
        handler.handle_message(cmd_pause)
    )
    changed = handler.ingest_record(
        "CRITICAL",
        "tldw.app.db",
        "2026-12-23 09:00:04 - tldw.app.db - CRITICAL - db locked",
    )
    fixtures["logs_changed_event.json"] = _envelope_dict(
        changed.to_control_message("logs-evt-1")
    )

    # 7. Command: copy_visible & copy_all.
    cmd_copy_vis = LogsCommandRequest(action="copy_visible").to_control_message(
        "logs-cmd-5"
    )
    fixtures["logs_command_copy_visible_request.json"] = _envelope_dict(cmd_copy_vis)
    fixtures["logs_command_copy_visible_response.json"] = _envelope_dict(
        handler.handle_message(cmd_copy_vis)
    )
    cmd_copy_all = LogsCommandRequest(action="copy_all").to_control_message(
        "logs-cmd-6"
    )
    fixtures["logs_command_copy_all_request.json"] = _envelope_dict(cmd_copy_all)
    fixtures["logs_command_copy_all_response.json"] = _envelope_dict(
        handler.handle_message(cmd_copy_all)
    )

    # 8. Command: report_bug when unavailable -> accepted=False.
    cmd_bug = LogsCommandRequest(action="report_bug").to_control_message("logs-cmd-7")
    fixtures["logs_command_report_bug_request.json"] = _envelope_dict(cmd_bug)
    fixtures["logs_command_report_bug_refused_response.json"] = _envelope_dict(
        handler.handle_message(cmd_bug)
    )

    # 9. Capped + paused snapshot fixture (verifies render cap + truncation status).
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
            LogsSnapshotRequest(reseed=False).to_control_message("logs-snap-3")
        )
    )

    # 10. Negative-control invalid command cases (shared by Python & Rust tests).
    fixtures["logs_invalid_commands.json"] = {
        "schema_version": LOGS_PROTOCOL_SCHEMA_VERSION,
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
                "name": "set_filter_too_long",
                "payload": {
                    "action": "set_filter",
                    "filter_text": "x" * (MAX_LOGS_FILTER_TEXT_CHARS + 1),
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
        ],
    }

    return fixtures


def write_logs_protocol_fixtures(directory: Path) -> list[Path]:
    """Write all canonical Logs protocol fixtures deterministically to ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, data in sorted(export_logs_protocol_fixtures().items()):
        path = directory / filename
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written
