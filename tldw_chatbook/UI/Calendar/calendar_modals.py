"""Safe Textual modal dialogs for Calendar CRUD, overlays, reminders, and CalDAV."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from typing import Any, ClassVar, Generic, Literal, TypeVar
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ValidationError as PydanticValidationError
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import HorizontalGroup, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches, QueryError
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Label, Select, Static, TextArea

from tldw_chatbook.Calendar_Interop.constants import (
    DEFAULT_SYNC_INTERVAL_MINUTES,
    DEFAULT_SYNC_LOOKAHEAD_DAYS,
    DEFAULT_SYNC_LOOKBACK_DAYS,
)
from tldw_chatbook.Calendar_Interop.errors import CalendarValidationError
from tldw_chatbook.Calendar_Interop.recurrence import (
    LocalRecurrenceRule,
    parse_temporal_value,
)
from tldw_chatbook.UI.Calendar.calendar_models import is_occurrence_edit_locked
from tldw_chatbook.Widgets.confirmation_dialog import confirm_quit_discarding_edits
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalDavAccountVerifyRequest,
    CalendarAnnotationCreateRequest,
    CalendarCreateRequest,
    CalendarItemCreateRequest,
    CalendarItemUpdateRequest,
    CalendarLinkCreateRequest,
    CalendarLinkResponse,
    CalendarRecurrenceRequest,
    CalendarReminderCreateRequest,
    CalendarResponse,
    CalendarViewItemResponse,
    ExternalCalendarAccountCreateRequest,
    ExternalCalendarBindingCreateRequest,
    _validate_iso_temporal,
)

_T = TypeVar("_T")

_SAFE_LINK_TARGET_TYPES = frozenset(
    {"note", "media", "conversation", "scheduled_task"}
)
_UNSAFE_LINK_SCHEMES = frozenset(
    {
        "http",
        "https",
        "javascript",
        "data",
        "vbscript",
        "file",
        "mailto",
        "ftp",
        "ssh",
        "tel",
    }
)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _is_select_empty(value: Any) -> bool:
    """Return True when a Textual Select holds no selection (BLANK, NULL, or None)."""
    return value is None or value is Select.BLANK or value is Select.NULL


def _format_pydantic_error(exc: Exception) -> str:
    if isinstance(exc, PydanticValidationError):
        parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(seg) for seg in err.get("loc", ()))
            msg = str(err.get("msg", "Invalid value"))
            parts.append(f"{loc}: {msg}" if loc else msg)
        return "; ".join(parts) or str(exc)
    return str(exc)


def _parse_tags(raw: str) -> list[str]:
    seen: set[str] = set()
    tags: list[str] = []
    for chunk in raw.split(","):
        tag = chunk.strip()
        if tag and tag not in seen:
            seen.add(tag)
            tags.append(tag)
    return tags


def _validate_timezone(tz_name: str) -> str:
    cleaned = tz_name.strip()
    if not cleaned:
        raise ValueError("Timezone is required.")
    try:
        ZoneInfo(cleaned)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unsupported timezone: {cleaned}") from exc
    return cleaned


def _is_insecure_non_loopback_base_url(server_base_url: str | None) -> bool:
    if not server_base_url or not server_base_url.strip():
        return False
    parsed = urlsplit(server_base_url.strip())
    if parsed.scheme.lower() != "http":
        return False
    host = (parsed.hostname or "").strip().lower().strip("[]")
    return host not in _LOOPBACK_HOSTS


def _validate_internal_link_fields(
    target_type: str,
    target_id: str,
    url: str | None,
) -> str | None:
    if target_type not in _SAFE_LINK_TARGET_TYPES:
        return f"Unsupported internal link target type: {target_type}"
    if not target_id or any(ord(ch) < 32 for ch in target_id):
        return "Target ID is required and may not contain control characters."
    parsed_id = urlsplit(target_id)
    if (
        parsed_id.netloc
        or "://" in target_id
        or parsed_id.scheme.lower() in _UNSAFE_LINK_SCHEMES
    ):
        return "Target ID must be an internal identifier, not an external URL."
    if url:
        if any(ord(ch) < 32 for ch in url):
            return "Link URL may not contain control characters."
        parsed_url = urlsplit(url)
        if parsed_url.scheme or parsed_url.netloc or url.startswith("//"):
            return "Only relative internal route URLs (or blank) are allowed."
    return None


def _hash_presence(secret: str) -> str:
    """Return a non-reversible fingerprint so dirty tracking never stores secrets."""
    if not secret:
        return ""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _validate_and_normalize_caldav_url(
    raw_url: str, *, source_mode: str
) -> tuple[str | None, str | None]:
    """Normalize CalDAV URL scheme and enforce HTTPS unless allowlisted in local mode."""
    lower_url = raw_url.lower()
    if lower_url.startswith("https://"):
        normalized = "https://" + raw_url[8:]
    elif lower_url.startswith("http://"):
        normalized = "http://" + raw_url[7:]
        from tldw_chatbook.Calendar_Interop.caldav_egress import (
            is_http_allowed_for_caldav_url,
        )

        if not (
            source_mode == "local" and is_http_allowed_for_caldav_url(normalized)
        ):
            if source_mode == "local":
                return (
                    None,
                    "CalDAV server_url must start with https:// "
                    "(plain http:// is refused unless the host is in "
                    "[web_security] allowed_hosts).",
                )
            return (
                None,
                "CalDAV server_url must start with https:// (non-HTTPS URLs are refused).",
            )
    else:
        return (
            None,
            "CalDAV server_url must start with https:// (non-HTTPS URLs are refused).",
        )

    parsed_url = urlsplit(normalized)
    if not parsed_url.netloc:
        return None, "CalDAV server_url must include a valid host."
    return normalized, None


class _CalendarSafeModal(SafeModalDismissMixin, ModalScreen[_T], Generic[_T]):
    """Shared safe dismissal, backdrop handling, and quit-confirmation parity."""

    BINDINGS: ClassVar = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    def __init__(
        self,
        *,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        combined = (
            f"calendar-modal-screen {classes.strip()}"
            if classes and classes.strip()
            else "calendar-modal-screen"
        )
        super().__init__(id=id, classes=combined)

    def _focus_auto_target(self) -> None:
        if self.focused is None and self.AUTO_FOCUS:
            try:
                target = self.query_one(self.AUTO_FOCUS)
                if not target.disabled and target.can_focus:
                    target.focus()
            except (NoMatches, QueryError):
                pass

    def on_mount(self) -> None:
        """Focus the modal's default control after mount."""
        # Do not call super().on_mount(): Textual dispatches SafeModalDismissMixin.on_mount
        # separately for this Mount event.
        self._focus_auto_target()

    async def confirm_quit(self) -> bool:
        """Allow clean quit by default; dirty form subclasses override."""
        return True


class _CalendarFormModal(_CalendarSafeModal[_T], Generic[_T]):
    """Shared safe dismissal and Ctrl+Q dirty guard for form modals."""

    _error_selector: ClassVar[str] = ""
    _cancel_button_id: ClassVar[str] = ""
    _save_button_id: ClassVar[str] = ""

    def __init__(
        self,
        *,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._initial_state: Any = None

    def on_mount(self) -> None:
        """Initialize form controls and baseline state after mount."""
        # Do not call super().on_mount(): Textual dispatches SafeModalDismissMixin.on_mount
        # separately for this Mount event.
        self._after_form_mount()
        self._initial_state = self._snapshot_state()
        self._focus_auto_target()

    def _after_form_mount(self) -> None:
        """Hook for subclasses to sync mount-time control state."""

    def _snapshot_state(self) -> Any:
        """Return a comparable snapshot of current form control values."""
        return None

    def _is_dirty(self) -> bool:
        if self._initial_state is None:
            return False
        try:
            return self._snapshot_state() != self._initial_state
        except (NoMatches, QueryError):
            return False

    def _save(self) -> None:
        raise NotImplementedError

    def _show_error(self, message: str) -> None:
        if not self._error_selector:
            return
        try:
            self.query_one(self._error_selector, Static).update(message)
        except (NoMatches, QueryError):
            pass

    def _clear_error(self) -> None:
        self._show_error("")

    async def confirm_quit(self) -> bool:
        """Confirm before Ctrl+Q discards unsaved form edits (ADR-299)."""
        if not self._is_dirty():
            return True
        return await confirm_quit_discarding_edits(
            self,
            "You have unsaved changes in this calendar form.",
        )

    @on(Button.Pressed)
    async def _handle_form_buttons(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if btn_id and btn_id == self._cancel_button_id:
            event.stop()
            await self.request_safe_cancel(source="button")
        elif btn_id and btn_id == self._save_button_id:
            event.stop()
            self._save()


class CalendarOccurrenceScopeModal(_CalendarSafeModal[str | None]):
    """Modal for selecting recurrence scope when editing or deleting an occurrence."""

    SAFE_MODAL_CONTENT = "#calendar-scope-modal"
    AUTO_FOCUS = "#calendar-scope-single"

    BINDINGS: ClassVar = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
        Binding("1", "choose_scope('single')", "This occurrence", show=False),
        Binding("2", "choose_second", "Following or series", show=False),
        Binding("3", "choose_third", "Entire series", show=False),
    ]

    def __init__(
        self,
        *,
        mode: Literal["edit", "delete"],
        item_title: str,
        occurrence_label: str = "",
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        if mode not in {"edit", "delete"}:
            raise ValueError(f"Unsupported occurrence scope modal mode: {mode!r}")
        super().__init__(id=id, classes=classes)
        self._mode: Literal["edit", "delete"] = mode
        self._item_title = item_title
        self._occurrence_label = occurrence_label

    def compose(self) -> ComposeResult:
        is_edit = self._mode == "edit"
        title = "Edit Recurring Occurrence" if is_edit else "Delete Recurring Occurrence"
        prompt = (
            "Choose which occurrences to edit (1: this only, 2: this & following, 3: entire series):"
            if is_edit
            else "Choose whether to cancel only this occurrence or delete the entire series (1/2):"
        )
        with VerticalScroll(id="calendar-scope-modal", classes="calendar-modal-dialog"):
            yield Static(title, classes="dialog-title", markup=False)
            if self._item_title:
                yield Static(
                    f"Item: {self._item_title}",
                    id="calendar-scope-item-title",
                    classes="form-description",
                    markup=False,
                )
            if self._occurrence_label:
                yield Static(
                    f"Occurrence: {self._occurrence_label}",
                    id="calendar-scope-occurrence",
                    classes="form-description",
                    markup=False,
                )
            yield Static(prompt, classes="form-description", markup=False)
            if is_edit:
                yield Button(
                    Content("This occurrence only"),
                    id="calendar-scope-single",
                    variant="primary",
                    classes="action-button primary",
                )
                yield Button(
                    Content("This and following"),
                    id="calendar-scope-following",
                    classes="action-button",
                )
                yield Button(
                    Content("Entire series"),
                    id="calendar-scope-series",
                    classes="action-button",
                )
            else:
                yield Button(
                    Content("Cancel this occurrence"),
                    id="calendar-scope-single",
                    variant="primary",
                    classes="action-button primary",
                )
                yield Button(
                    Content("Delete entire series"),
                    id="calendar-scope-series",
                    variant="error",
                    classes="action-button",
                )
            with HorizontalGroup(classes="dialog-buttons button-group-right"):
                yield Button(
                    Content("Cancel"),
                    id="calendar-scope-cancel",
                    classes="action-button",
                )

    def action_choose_scope(self, scope: str) -> None:
        """Dismiss with the chosen occurrence scope."""
        self.dismiss_safe_once(scope)

    def action_choose_second(self) -> None:
        """Shortcut '2': 'following' in edit mode, 'series' in delete mode."""
        self.dismiss_safe_once("following" if self._mode == "edit" else "series")

    def action_choose_third(self) -> None:
        """Shortcut '3': 'series' in edit mode; ignored in delete mode."""
        if self._mode == "edit":
            self.dismiss_safe_once("series")

    @on(Button.Pressed)
    async def _handle_scope_buttons(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if btn_id == "calendar-scope-single":
            event.stop()
            self.dismiss_safe_once("single")
        elif btn_id == "calendar-scope-following" and self._mode == "edit":
            event.stop()
            self.dismiss_safe_once("following")
        elif btn_id == "calendar-scope-series":
            event.stop()
            self.dismiss_safe_once("series")
        elif btn_id == "calendar-scope-cancel":
            event.stop()
            await self.request_safe_cancel(source="button")


class CalendarCreateModal(_CalendarFormModal[CalendarCreateRequest | None]):
    """Modal for creating a new local or server calendar."""

    SAFE_MODAL_CONTENT = "#calendar-create-modal"
    AUTO_FOCUS = "#calendar-create-name"
    _error_selector = "#calendar-create-error"
    _cancel_button_id = "calendar-create-cancel"
    _save_button_id = "calendar-create-save"

    def __init__(
        self,
        *,
        default_timezone: str = "UTC",
        source_mode: str = "local",
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._default_timezone = default_timezone or "UTC"
        self._source_mode = source_mode or "local"

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="calendar-create-modal", classes="calendar-modal-dialog"):
            yield Static(
                f"New Calendar ({self._source_mode})",
                classes="dialog-title",
                markup=False,
            )
            yield Label("Name *", classes="form-label", markup=False)
            yield Input(
                placeholder="Calendar name",
                id="calendar-create-name",
                classes="form-input",
            )
            yield Label("Description", classes="form-label", markup=False)
            yield Input(
                placeholder="Optional description",
                id="calendar-create-description",
                classes="form-input",
            )
            yield Label("Timezone *", classes="form-label", markup=False)
            yield Input(
                value=self._default_timezone,
                placeholder="IANA timezone (e.g. UTC or America/Los_Angeles)",
                id="calendar-create-timezone",
                classes="form-input",
            )
            yield Label("Color", classes="form-label", markup=False)
            yield Input(
                placeholder="Optional color (e.g. #3b82f6)",
                id="calendar-create-color",
                classes="form-input",
            )
            yield Label("Visibility", classes="form-label", markup=False)
            yield Select(
                [("Private", "private"), ("Shared", "shared"), ("Public", "public")],
                value="private",
                allow_blank=False,
                id="calendar-create-visibility",
                classes="form-select",
            )
            yield Static(
                "",
                id="calendar-create-error",
                classes="calendar-modal-error",
                markup=False,
            )
            with HorizontalGroup(classes="dialog-buttons button-group-right"):
                yield Button(
                    "Cancel", id="calendar-create-cancel", classes="action-button"
                )
                yield Button(
                    "Create",
                    id="calendar-create-save",
                    variant="primary",
                    classes="action-button primary",
                )

    def _snapshot_state(self) -> tuple[str, str, str, str, str]:
        return (
            self.query_one("#calendar-create-name", Input).value,
            self.query_one("#calendar-create-description", Input).value,
            self.query_one("#calendar-create-timezone", Input).value,
            self.query_one("#calendar-create-color", Input).value,
            str(self.query_one("#calendar-create-visibility", Select).value),
        )

    def _save(self) -> None:
        name = self.query_one("#calendar-create-name", Input).value.strip()
        description = (
            self.query_one("#calendar-create-description", Input).value.strip() or None
        )
        tz_name = self.query_one("#calendar-create-timezone", Input).value.strip()
        color = self.query_one("#calendar-create-color", Input).value.strip() or None
        visibility = str(self.query_one("#calendar-create-visibility", Select).value)
        try:
            payload = CalendarCreateRequest(
                name=name,
                description=description,
                timezone=tz_name,
                color=color,
                visibility=visibility,
            )
        except (PydanticValidationError, ValueError) as exc:
            self._show_error(_format_pydantic_error(exc))
            return
        self._clear_error()
        self.dismiss_safe_once(payload)


class CalendarItemModal(
    _CalendarFormModal[CalendarItemCreateRequest | CalendarItemUpdateRequest | None]
):
    """Modal for creating or editing a calendar item (including occurrence-locked edits)."""

    SAFE_MODAL_CONTENT = "#calendar-item-modal"
    AUTO_FOCUS = "#calendar-item-title"
    _error_selector = "#calendar-item-error"
    _cancel_button_id = "calendar-item-cancel"
    _save_button_id = "calendar-item-save"

    def __init__(
        self,
        calendars: Sequence[CalendarResponse] = (),
        editing_item: CalendarViewItemResponse | None = None,
        *,
        edit_scope: Literal["series", "single", "following"] = "series",
        capability_notice: str | None = None,
        default_calendar_id: int | None = None,
        default_timezone: str = "UTC",
        default_date: str | None = None,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        if edit_scope not in {"series", "single", "following"}:
            raise ValueError(f"Unsupported edit_scope: {edit_scope!r}")
        super().__init__(id=id, classes=classes)
        self._calendars: list[CalendarResponse] = list(calendars)
        self._editing_item = editing_item
        self._edit_scope: Literal["series", "single", "following"] = edit_scope
        self._capability_notice: str | None = (
            capability_notice.strip()
            if isinstance(capability_notice, str) and capability_notice.strip()
            else None
        )
        self._occurrence_locked = (
            is_occurrence_edit_locked(editing_item)
            if (editing_item is not None and edit_scope == "series")
            else False
        )
        self._default_calendar_id = default_calendar_id
        self._default_timezone = default_timezone or "UTC"
        self._default_date = default_date
        self._initial_edit_values: dict[str, Any] = self._build_initial_values()

    def _build_initial_values(self) -> dict[str, Any]:
        item = self._editing_item
        if item is None:
            cal_id = self._default_calendar_id
            if cal_id is None and self._calendars:
                cal_id = self._calendars[0].id
            start_default = (
                f"{self._default_date}T09:00:00+00:00" if self._default_date else ""
            )
            return {
                "calendar_id": cal_id,
                "kind": "event",
                "title": "",
                "description": "",
                "location": "",
                "start_at": start_default,
                "end_at": "",
                "due_at": "",
                "timezone": self._default_timezone,
                "all_day": False,
                "status": "confirmed",
                "local_tags": [],
                "rrule": "",
            }

        metadata = item.metadata if isinstance(item.metadata, dict) else {}
        cal_tz = None
        if item.calendar_id is not None:
            for cal in self._calendars:
                if cal.id == item.calendar_id:
                    cal_tz = cal.timezone
                    break
        tz_val = str(
            metadata.get("timezone") or cal_tz or self._default_timezone or "UTC"
        )
        if self._edit_scope in {"single", "following"}:
            start_val = str(item.start_at or "")
            due_val = str(item.due_at or "")
        else:
            start_val = str(metadata.get("item_start_at") or item.start_at or "")
            due_val = str(metadata.get("item_due_at") or item.due_at or "")
        return {
            "calendar_id": item.calendar_id,
            "kind": str(item.kind or "event"),
            "title": str(item.title or ""),
            "description": str(item.description or ""),
            "location": str(item.location or ""),
            "start_at": start_val,
            "end_at": str(item.end_at or ""),
            "due_at": due_val,
            "timezone": tz_val,
            "all_day": bool(item.all_day),
            "status": str(item.status or "confirmed"),
            "local_tags": list(item.local_tags),
            "rrule": "",
        }

    def _calendar_options(self) -> list[tuple[Content, int]]:
        options = [(Content(cal.name), cal.id) for cal in self._calendars]
        target_id = self._initial_edit_values["calendar_id"]
        if target_id is not None and not any(val == target_id for _, val in options):
            options.append((Content(f"Calendar #{target_id}"), int(target_id)))
        return options

    def compose(self) -> ComposeResult:
        is_edit = self._editing_item is not None
        vals = self._initial_edit_values
        lock_time_and_kind = is_edit and self._occurrence_locked
        ro_cls = "calendar-readonly-field"

        with Vertical(id="calendar-item-modal", classes="calendar-modal-dialog"):
            if not is_edit:
                heading = "New Calendar Item"
            elif self._edit_scope == "single":
                heading = "Edit Single Occurrence"
            elif self._edit_scope == "following":
                heading = "Edit This and Following Occurrences"
            elif lock_time_and_kind:
                heading = "Edit Recurring Series Details"
            else:
                heading = "Edit Calendar Item"
            yield Static(heading, classes="dialog-title", markup=False)

            with VerticalScroll(id="calendar-item-fields", can_focus=False):
                banner_text: str | None = None
                if is_edit and self._edit_scope == "single":
                    banner_text = (
                        "Editing this occurrence only: saving detaches this occurrence "
                        "from the recurring series."
                    )
                elif is_edit and self._edit_scope == "following":
                    banner_text = (
                        "Editing this and following occurrences: saving splits the "
                        "recurring series starting at this occurrence. Leave RRULE blank "
                        "to preserve the split rule."
                    )
                elif lock_time_and_kind:
                    banner_text = (
                        "Recurring occurrence selected: kind, dates/times, and all-day are "
                        "locked. Changes to title, description, location, timezone, status, "
                        "or tags update the recurring series."
                    )
                    if self._capability_notice:
                        banner_text = f"{banner_text} {self._capability_notice}"
                elif is_edit and self._capability_notice:
                    banner_text = self._capability_notice

                if banner_text:
                    yield Static(
                        banner_text,
                        id="calendar-item-occurrence-banner",
                        classes="calendar-warning-banner",
                        markup=False,
                    )

                cal_options = self._calendar_options()
                yield Label("Calendar *", classes="form-label", markup=False)
                if cal_options:
                    yield Select(
                        cal_options,
                        value=vals["calendar_id"]
                        if vals["calendar_id"] is not None
                        else cal_options[0][1],
                        allow_blank=False,
                        disabled=is_edit,
                        id="calendar-item-calendar",
                        classes=f"form-select {ro_cls}" if is_edit else "form-select",
                    )
                else:
                    yield Select(
                        [],
                        allow_blank=True,
                        disabled=True,
                        id="calendar-item-calendar",
                        classes=f"form-select {ro_cls}",
                    )

                yield Label("Kind *", classes="form-label", markup=False)
                kind_classes = (
                    f"form-select {ro_cls}" if lock_time_and_kind else "form-select"
                )
                yield Select(
                    [("Event", "event"), ("Todo", "todo")],
                    value=vals["kind"] if vals["kind"] in {"event", "todo"} else "event",
                    allow_blank=False,
                    disabled=lock_time_and_kind,
                    id="calendar-item-kind",
                    classes=kind_classes,
                )

                yield Label("Title *", classes="form-label", markup=False)
                yield Input(
                    value=vals["title"],
                    placeholder="Item title",
                    id="calendar-item-title",
                    classes="form-input",
                )

                yield Label("Description", classes="form-label", markup=False)
                yield Input(
                    value=vals["description"],
                    placeholder="Optional description",
                    id="calendar-item-description",
                    classes="form-input",
                )

                yield Label("Location", classes="form-label", markup=False)
                yield Input(
                    value=vals["location"],
                    placeholder="Optional location",
                    id="calendar-item-location",
                    classes="form-input",
                )

                ro_input_cls = (
                    f"form-input {ro_cls}" if lock_time_and_kind else "form-input"
                )
                yield Label("Start At (ISO-8601)", classes="form-label", markup=False)
                yield Input(
                    value=vals["start_at"],
                    placeholder="2026-12-08T17:00:00+00:00 or 2026-12-08",
                    disabled=lock_time_and_kind,
                    id="calendar-item-start",
                    classes=ro_input_cls,
                )

                yield Label("End At (ISO-8601)", classes="form-label", markup=False)
                yield Input(
                    value=vals["end_at"],
                    placeholder="Optional end timestamp or date",
                    disabled=lock_time_and_kind,
                    id="calendar-item-end",
                    classes=ro_input_cls,
                )

                yield Label("Due At (ISO-8601)", classes="form-label", markup=False)
                yield Input(
                    value=vals["due_at"],
                    placeholder="Optional due timestamp or date (for todos)",
                    disabled=lock_time_and_kind,
                    id="calendar-item-due",
                    classes=ro_input_cls,
                )

                yield Label("Timezone", classes="form-label", markup=False)
                yield Input(
                    value=vals["timezone"],
                    placeholder="IANA timezone (e.g. UTC)",
                    id="calendar-item-timezone",
                    classes="form-input",
                )

                cb_cls = (
                    f"form-checkbox {ro_cls}" if lock_time_and_kind else "form-checkbox"
                )
                yield Checkbox(
                    Content("All-day"),
                    value=vals["all_day"],
                    disabled=lock_time_and_kind,
                    compact=True,
                    id="calendar-item-all-day",
                    classes=cb_cls,
                )

                yield Label("Status", classes="form-label", markup=False)
                yield Input(
                    value=vals["status"],
                    placeholder="confirmed / tentative / cancelled / completed",
                    id="calendar-item-status",
                    classes="form-input",
                )

                yield Label("Local Tags", classes="form-label", markup=False)
                yield Input(
                    value=", ".join(vals["local_tags"]),
                    placeholder="Comma-separated tags (e.g. architecture, focus)",
                    id="calendar-item-tags",
                    classes="form-input",
                )

                if not is_edit or self._edit_scope == "following":
                    yield Label("Recurrence Rule (RRULE)", classes="form-label", markup=False)
                    rrule_placeholder = (
                        "Optional RRULE override (leave blank to preserve split rule)"
                        if is_edit
                        else "Optional (e.g. FREQ=WEEKLY;BYDAY=TU)"
                    )
                    yield Input(
                        value="",
                        placeholder=rrule_placeholder,
                        id="calendar-item-rrule",
                        classes="form-input",
                    )

            yield Static(
                "",
                id="calendar-item-error",
                classes="calendar-modal-error",
                markup=False,
            )
            with HorizontalGroup(
                id="calendar-item-actions",
                classes="dialog-buttons button-group-right",
            ):
                yield Button(
                    "Cancel", id="calendar-item-cancel", classes="action-button"
                )
                yield Button(
                    "Save" if is_edit else "Create",
                    id="calendar-item-save",
                    variant="primary",
                    classes="action-button primary",
                )

    def _read_current_fields(self) -> dict[str, Any]:
        cal_val = self.query_one("#calendar-item-calendar", Select).value
        calendar_id = (
            None
            if _is_select_empty(cal_val)
            else int(cal_val)  # type: ignore[arg-type]
        )
        rrule = ""
        if self._editing_item is None or self._edit_scope == "following":
            rrule = self.query_one("#calendar-item-rrule", Input).value.strip()
        return {
            "calendar_id": calendar_id,
            "kind": str(self.query_one("#calendar-item-kind", Select).value),
            "title": self.query_one("#calendar-item-title", Input).value.strip(),
            "description": self.query_one("#calendar-item-description", Input).value.strip(),
            "location": self.query_one("#calendar-item-location", Input).value.strip(),
            "start_at": self.query_one("#calendar-item-start", Input).value.strip(),
            "end_at": self.query_one("#calendar-item-end", Input).value.strip(),
            "due_at": self.query_one("#calendar-item-due", Input).value.strip(),
            "timezone": self.query_one("#calendar-item-timezone", Input).value.strip(),
            "all_day": bool(self.query_one("#calendar-item-all-day", Checkbox).value),
            "status": self.query_one("#calendar-item-status", Input).value.strip(),
            "local_tags": _parse_tags(
                self.query_one("#calendar-item-tags", Input).value
            ),
            "rrule": rrule,
        }

    def _snapshot_state(self) -> tuple[Any, ...]:
        fields = self._read_current_fields()
        return (
            fields["calendar_id"],
            fields["kind"],
            fields["title"],
            fields["description"],
            fields["location"],
            fields["start_at"],
            fields["end_at"],
            fields["due_at"],
            fields["timezone"],
            fields["all_day"],
            fields["status"],
            tuple(fields["local_tags"]),
            fields["rrule"],
        )

    def _save(self) -> None:
        fields = self._read_current_fields()
        if self._editing_item is None:
            self._save_create(fields)
        else:
            self._save_edit(fields)

    def _save_create(self, fields: dict[str, Any]) -> None:
        if fields["calendar_id"] is None:
            self._show_error("Select or create a calendar before adding items.")
            return
        try:
            for temporal_key in ("start_at", "end_at", "due_at"):
                raw = fields[temporal_key]
                if raw:
                    _validate_iso_temporal(raw)
            if fields["rrule"]:
                LocalRecurrenceRule.from_rrule(fields["rrule"], strict=False)
            recurrence = (
                CalendarRecurrenceRequest(
                    rrule=fields["rrule"],
                    timezone=fields["timezone"] or None,
                )
                if fields["rrule"]
                else None
            )
            payload = CalendarItemCreateRequest(
                calendar_id=fields["calendar_id"],
                kind=fields["kind"],
                title=fields["title"],
                description=fields["description"] or None,
                location=fields["location"] or None,
                start_at=fields["start_at"] or None,
                end_at=fields["end_at"] or None,
                due_at=fields["due_at"] or None,
                timezone=fields["timezone"] or None,
                all_day=fields["all_day"],
                status=fields["status"] or "confirmed",
                local_tags=fields["local_tags"] or None,
                recurrence=recurrence,
            )
        except (PydanticValidationError, ValueError, CalendarValidationError) as exc:
            self._show_error(_format_pydantic_error(exc))
            return
        self._clear_error()
        self.dismiss_safe_once(payload)

    def _save_edit(self, fields: dict[str, Any]) -> None:
        initial = self._initial_edit_values
        changed: dict[str, Any] = {}
        allowed_fields = (
            ("title", "description", "location", "timezone", "status", "local_tags")
            if self._occurrence_locked
            else (
                "kind",
                "title",
                "description",
                "location",
                "start_at",
                "end_at",
                "due_at",
                "timezone",
                "all_day",
                "status",
                "local_tags",
            )
        )
        nullable_text = {"description", "location", "start_at", "end_at", "due_at", "timezone"}
        for key in allowed_fields:
            new_val = fields[key]
            old_val = initial[key]
            if new_val != old_val:
                if key in nullable_text:
                    changed[key] = new_val or None
                else:
                    changed[key] = new_val

        try:
            if not self._occurrence_locked:
                for temporal_key in ("start_at", "end_at", "due_at"):
                    if temporal_key in changed and changed[temporal_key]:
                        _validate_iso_temporal(changed[temporal_key])
                effective_kind = changed.get("kind", initial["kind"])
                effective_start = changed.get("start_at", initial["start_at"] or None)
                effective_due = changed.get("due_at", initial["due_at"] or None)
                if effective_kind == "event" and not effective_start:
                    raise ValueError("Calendar events require start_at")
                if effective_kind == "todo" and not (effective_start or effective_due):
                    raise ValueError("Calendar todos require due_at or start_at")
            if self._edit_scope == "following" and fields["rrule"]:
                LocalRecurrenceRule.from_rrule(fields["rrule"], strict=True)
                changed["recurrence"] = CalendarRecurrenceRequest(
                    rrule=fields["rrule"],
                    timezone=fields["timezone"] or None,
                )
            patch = CalendarItemUpdateRequest(**changed)
        except (PydanticValidationError, ValueError, CalendarValidationError) as exc:
            self._show_error(_format_pydantic_error(exc))
            return

        self._clear_error()
        self.dismiss_safe_once(patch)


class CalendarTagsModal(_CalendarFormModal[list[str] | None]):
    """Modal for editing local tags on a local or provider calendar item."""

    SAFE_MODAL_CONTENT = "#calendar-tags-modal"
    AUTO_FOCUS = "#calendar-tags-input"
    _error_selector = "#calendar-tags-error"
    _cancel_button_id = "calendar-tags-cancel"
    _save_button_id = "calendar-tags-save"

    def __init__(
        self,
        *,
        item_title: str = "",
        current_tags: Sequence[str] = (),
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._item_title = item_title
        self._current_tags = list(current_tags)

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="calendar-tags-modal", classes="calendar-modal-dialog"):
            yield Static("Edit Local Tags", classes="dialog-title", markup=False)
            if self._item_title:
                yield Static(
                    f"Item: {self._item_title}",
                    classes="form-description",
                    markup=False,
                )
            yield Label("Tags (comma-separated)", classes="form-label", markup=False)
            yield Input(
                value=", ".join(self._current_tags),
                placeholder="e.g. architecture, focus, urgent",
                id="calendar-tags-input",
                classes="form-input",
            )
            yield Static(
                "",
                id="calendar-tags-error",
                classes="calendar-modal-error",
                markup=False,
            )
            with HorizontalGroup(classes="dialog-buttons button-group-right"):
                yield Button(
                    "Cancel", id="calendar-tags-cancel", classes="action-button"
                )
                yield Button(
                    "Save Tags",
                    id="calendar-tags-save",
                    variant="primary",
                    classes="action-button primary",
                )

    def _snapshot_state(self) -> tuple[str, ...]:
        return tuple(_parse_tags(self.query_one("#calendar-tags-input", Input).value))

    def _save(self) -> None:
        raw = self.query_one("#calendar-tags-input", Input).value
        tags = _parse_tags(raw)
        if any(len(tag) > 100 or any(ord(ch) < 32 for ch in tag) for tag in tags):
            self._show_error(
                "Each tag must be at most 100 characters with no control characters."
            )
            return
        self._clear_error()
        self.dismiss_safe_once(tags)


class CalendarAnnotationModal(
    _CalendarFormModal[CalendarAnnotationCreateRequest | None]
):
    """Modal for adding a local annotation to a calendar item."""

    SAFE_MODAL_CONTENT = "#calendar-annotation-modal"
    AUTO_FOCUS = "#calendar-annotation-body"
    _error_selector = "#calendar-annotation-error"
    _cancel_button_id = "calendar-annotation-cancel"
    _save_button_id = "calendar-annotation-save"

    def __init__(
        self,
        *,
        item_title: str = "",
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._item_title = item_title

    def compose(self) -> ComposeResult:
        with VerticalScroll(
            id="calendar-annotation-modal", classes="calendar-modal-dialog"
        ):
            yield Static("Add Annotation", classes="dialog-title", markup=False)
            if self._item_title:
                yield Static(
                    f"Item: {self._item_title}",
                    classes="form-description",
                    markup=False,
                )
            yield Label("Annotation Note *", classes="form-label", markup=False)
            yield TextArea(
                id="calendar-annotation-body",
                classes="form-textarea",
            )
            yield Label("Optional Tags", classes="form-label", markup=False)
            yield Input(
                placeholder="Comma-separated tags (optional)",
                id="calendar-annotation-tags",
                classes="form-input",
            )
            yield Static(
                "",
                id="calendar-annotation-error",
                classes="calendar-modal-error",
                markup=False,
            )
            with HorizontalGroup(classes="dialog-buttons button-group-right"):
                yield Button(
                    "Cancel", id="calendar-annotation-cancel", classes="action-button"
                )
                yield Button(
                    "Add Annotation",
                    id="calendar-annotation-save",
                    variant="primary",
                    classes="action-button primary",
                )

    def _snapshot_state(self) -> tuple[str, tuple[str, ...]]:
        return (
            self.query_one("#calendar-annotation-body", TextArea).text,
            tuple(_parse_tags(self.query_one("#calendar-annotation-tags", Input).value)),
        )

    def _save(self) -> None:
        body = self.query_one("#calendar-annotation-body", TextArea).text.strip()
        tags = _parse_tags(self.query_one("#calendar-annotation-tags", Input).value)
        try:
            payload = CalendarAnnotationCreateRequest(
                body=body,
                tags=tags or None,
            )
        except (PydanticValidationError, ValueError) as exc:
            self._show_error(_format_pydantic_error(exc))
            return
        self._clear_error()
        self.dismiss_safe_once(payload)


class CalendarLinksModal(_CalendarFormModal[dict[str, Any] | None]):
    """Modal for adding a new internal link or deleting an existing item link."""

    SAFE_MODAL_CONTENT = "#calendar-links-modal"
    AUTO_FOCUS = "#calendar-link-target-id"
    _error_selector = "#calendar-links-error"
    _cancel_button_id = "calendar-links-cancel"
    _save_button_id = "calendar-links-save"

    def __init__(
        self,
        *,
        item_title: str = "",
        links: Sequence[CalendarLinkResponse] = (),
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._item_title = item_title
        self._links = list(links)

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="calendar-links-modal", classes="calendar-modal-dialog"):
            yield Static("Manage Item Links", classes="dialog-title", markup=False)
            if self._item_title:
                yield Static(
                    f"Item: {self._item_title}",
                    classes="form-description",
                    markup=False,
                )

            yield Label("Existing Links", classes="form-section-title", markup=False)
            if not self._links:
                yield Static(
                    "No existing links.",
                    id="calendar-links-empty",
                    classes="status-label",
                    markup=False,
                )
            else:
                for lnk in self._links:
                    label = lnk.label or lnk.target_id
                    with HorizontalGroup(classes="calendar-sync-row h-auto"):
                        yield Button(
                            Content("Delete"),
                            id=f"calendar-link-delete-{lnk.id}",
                            variant="error",
                            classes="action-button",
                        )
                        yield Static(
                            f"{label} [{lnk.target_type}:{lnk.target_id}]",
                            classes="w-fill",
                            markup=False,
                        )

            yield Label("Add Internal Link", classes="form-section-title", markup=False)
            yield Label("Target Type *", classes="form-label", markup=False)
            yield Select(
                [
                    ("Note", "note"),
                    ("Media", "media"),
                    ("Conversation", "conversation"),
                    ("Scheduled Task", "scheduled_task"),
                ],
                value="note",
                allow_blank=False,
                id="calendar-link-target-type",
                classes="form-select",
            )
            yield Label("Target ID *", classes="form-label", markup=False)
            yield Input(
                placeholder="Internal target ID (e.g. note-42)",
                id="calendar-link-target-id",
                classes="form-input",
            )
            yield Label("Label", classes="form-label", markup=False)
            yield Input(
                placeholder="Display label (optional)",
                id="calendar-link-label",
                classes="form-input",
            )
            yield Label("Relative URL", classes="form-label", markup=False)
            yield Input(
                placeholder="Optional relative path (e.g. /schedules)",
                id="calendar-link-url",
                classes="form-input",
            )
            yield Static(
                "",
                id="calendar-links-error",
                classes="calendar-modal-error",
                markup=False,
            )
            with HorizontalGroup(classes="dialog-buttons button-group-right"):
                yield Button(
                    "Close", id="calendar-links-cancel", classes="action-button"
                )
                yield Button(
                    "Add Link",
                    id="calendar-links-save",
                    variant="primary",
                    classes="action-button primary",
                )

    def _snapshot_state(self) -> tuple[str, str, str, str]:
        return (
            str(self.query_one("#calendar-link-target-type", Select).value),
            self.query_one("#calendar-link-target-id", Input).value,
            self.query_one("#calendar-link-label", Input).value,
            self.query_one("#calendar-link-url", Input).value,
        )

    @on(Button.Pressed)
    async def _handle_link_delete(self, event: Button.Pressed) -> None:
        btn_id = event.button.id or ""
        if btn_id.startswith("calendar-link-delete-"):
            event.stop()
            try:
                link_id = int(btn_id.removeprefix("calendar-link-delete-"))
            except ValueError:
                return
            self.dismiss_safe_once({"action": "delete", "link_id": link_id})

    def _save(self) -> None:
        target_type = str(
            self.query_one("#calendar-link-target-type", Select).value
        ).strip()
        target_id = self.query_one("#calendar-link-target-id", Input).value.strip()
        label = self.query_one("#calendar-link-label", Input).value.strip() or None
        url = self.query_one("#calendar-link-url", Input).value.strip() or None
        err = _validate_internal_link_fields(target_type, target_id, url)
        if err is not None:
            self._show_error(err)
            return
        try:
            payload = CalendarLinkCreateRequest(
                target_type=target_type,
                target_id=target_id,
                label=label,
                url=url,
            )
        except (PydanticValidationError, ValueError) as exc:
            self._show_error(_format_pydantic_error(exc))
            return
        self._clear_error()
        self.dismiss_safe_once({"action": "create", "payload": payload})


class CalendarReminderModal(_CalendarFormModal[CalendarReminderCreateRequest | None]):
    """Modal for creating a linked reminder task for a calendar item."""

    SAFE_MODAL_CONTENT = "#calendar-reminder-modal"
    AUTO_FOCUS = "#calendar-reminder-title"
    _error_selector = "#calendar-reminder-error"
    _cancel_button_id = "calendar-reminder-cancel"
    _save_button_id = "calendar-reminder-save"

    def __init__(
        self,
        *,
        calendar_item_id: int,
        default_title: str = "",
        default_run_at: str | None = None,
        default_timezone: str = "UTC",
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._calendar_item_id = int(calendar_item_id)
        self._default_title = default_title
        self._default_run_at = default_run_at or ""
        self._default_timezone = default_timezone or "UTC"

    def compose(self) -> ComposeResult:
        with VerticalScroll(
            id="calendar-reminder-modal", classes="calendar-modal-dialog"
        ):
            yield Static("Create Calendar Reminder", classes="dialog-title", markup=False)
            yield Label("Title *", classes="form-label", markup=False)
            yield Input(
                value=self._default_title,
                placeholder="Reminder title",
                id="calendar-reminder-title",
                classes="form-input",
            )
            yield Label("Notes", classes="form-label", markup=False)
            yield Input(
                placeholder="Optional reminder message",
                id="calendar-reminder-body",
                classes="form-input",
            )
            yield Label("Schedule Kind *", classes="form-label", markup=False)
            yield Select(
                [("One-time", "one_time"), ("Recurring (Cron)", "recurring")],
                value="one_time",
                allow_blank=False,
                id="calendar-reminder-kind",
                classes="form-select",
            )
            yield Label("Run At (ISO-8601 datetime)", classes="form-label", markup=False)
            yield Input(
                value=self._default_run_at,
                placeholder="2026-12-08T16:45:00+00:00",
                id="calendar-reminder-run-at",
                classes="form-input",
            )
            yield Label("Cron Expression (5-field)", classes="form-label", markup=False)
            yield Input(
                placeholder="0 9 * * 1-5 (required for recurring)",
                id="calendar-reminder-cron",
                classes="form-input",
            )
            yield Label("Timezone *", classes="form-label", markup=False)
            yield Input(
                value=self._default_timezone,
                placeholder="IANA timezone (e.g. UTC)",
                id="calendar-reminder-timezone",
                classes="form-input",
            )
            yield Checkbox(
                Content("Enabled"),
                value=True,
                compact=True,
                id="calendar-reminder-enabled",
                classes="form-checkbox",
            )
            yield Static(
                "",
                id="calendar-reminder-error",
                classes="calendar-modal-error",
                markup=False,
            )
            with HorizontalGroup(classes="dialog-buttons button-group-right"):
                yield Button(
                    "Cancel", id="calendar-reminder-cancel", classes="action-button"
                )
                yield Button(
                    "Create Reminder",
                    id="calendar-reminder-save",
                    variant="primary",
                    classes="action-button primary",
                )

    def _after_form_mount(self) -> None:
        self._sync_schedule_kind_fields("one_time")

    @on(Select.Changed, "#calendar-reminder-kind")
    def _on_kind_changed(self, event: Select.Changed) -> None:
        self._sync_schedule_kind_fields(str(event.value))

    def _sync_schedule_kind_fields(self, kind: str) -> None:
        one_time = kind == "one_time"
        run_at = self.query_one("#calendar-reminder-run-at", Input)
        cron = self.query_one("#calendar-reminder-cron", Input)
        run_at.disabled = not one_time
        run_at.set_class(not one_time, "calendar-readonly-field")
        cron.disabled = one_time
        cron.set_class(one_time, "calendar-readonly-field")

    def _snapshot_state(self) -> tuple[str, str, str, str, str, str, bool]:
        return (
            self.query_one("#calendar-reminder-title", Input).value,
            self.query_one("#calendar-reminder-body", Input).value,
            str(self.query_one("#calendar-reminder-kind", Select).value),
            self.query_one("#calendar-reminder-run-at", Input).value,
            self.query_one("#calendar-reminder-cron", Input).value,
            self.query_one("#calendar-reminder-timezone", Input).value,
            bool(self.query_one("#calendar-reminder-enabled", Checkbox).value),
        )

    def _save(self) -> None:
        title = self.query_one("#calendar-reminder-title", Input).value.strip()
        body = self.query_one("#calendar-reminder-body", Input).value.strip() or None
        kind = str(self.query_one("#calendar-reminder-kind", Select).value)
        run_at = self.query_one("#calendar-reminder-run-at", Input).value.strip() or None
        cron = self.query_one("#calendar-reminder-cron", Input).value.strip() or None
        tz_raw = self.query_one("#calendar-reminder-timezone", Input).value.strip()
        enabled = bool(self.query_one("#calendar-reminder-enabled", Checkbox).value)

        try:
            tz_name = _validate_timezone(tz_raw) if tz_raw else None
            if kind == "one_time":
                if not run_at:
                    raise ValueError("run_at is required for one_time reminders.")
                parsed_run_at, is_date_only = parse_temporal_value(run_at)
                if is_date_only or not isinstance(parsed_run_at, datetime):
                    raise ValueError(
                        "run_at must be an ISO-8601 datetime timestamp."
                    )
            else:
                if not cron:
                    raise ValueError("cron is required for recurring reminders.")
                from croniter import croniter

                if not croniter.is_valid(cron):
                    raise ValueError(f"Invalid cron expression: {cron}")
                if not tz_name:
                    raise ValueError("timezone is required for recurring reminders.")

            payload = CalendarReminderCreateRequest(
                calendar_item_id=self._calendar_item_id,
                title=title,
                body=body,
                schedule_kind=kind,  # type: ignore[arg-type]
                run_at=run_at if kind == "one_time" else None,
                cron=cron if kind == "recurring" else None,
                timezone=tz_name,
                enabled=enabled,
            )
        except (PydanticValidationError, ValueError) as exc:
            self._show_error(_format_pydantic_error(exc))
            return

        self._clear_error()
        self.dismiss_safe_once(payload)


class CalDavAccountModal(
    _CalendarFormModal[ExternalCalendarAccountCreateRequest | None]
):
    """Modal for adding a server-managed or local keyring-backed CalDAV account."""

    SAFE_MODAL_CONTENT = "#calendar-caldav-account-modal"
    AUTO_FOCUS = "#calendar-caldav-name"
    _error_selector = "#calendar-caldav-error"
    _cancel_button_id = "calendar-caldav-cancel"
    _save_button_id = "calendar-caldav-save"

    def __init__(
        self,
        *,
        server_base_url: str | None = None,
        source_mode: str = "server",
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._server_base_url = server_base_url
        self._source_mode = source_mode or "server"

    def compose(self) -> ComposeResult:
        is_local = self._source_mode == "local"
        with VerticalScroll(
            id="calendar-caldav-account-modal", classes="calendar-modal-dialog"
        ):
            yield Static("Add CalDAV Account", classes="dialog-title", markup=False)
            if not is_local and _is_insecure_non_loopback_base_url(self._server_base_url):
                yield Static(
                    "Security warning: connected tldw_server URL uses plain HTTP on a "
                    "non-loopback host. CalDAV credentials submitted here are not "
                    "transport-encrypted between this client and tldw_server.",
                    id="calendar-caldav-transport-warning",
                    classes="calendar-warning-banner",
                    markup=False,
                )
            yield Label("Provider *", classes="form-label", markup=False)
            yield Input(
                value="caldav",
                placeholder="caldav",
                id="calendar-caldav-provider",
                classes="form-input",
            )
            yield Label("Display Name *", classes="form-label", markup=False)
            yield Input(
                placeholder="e.g. Fastmail Personal",
                id="calendar-caldav-name",
                classes="form-input",
            )
            url_label = (
                "CalDAV Server URL (https://; http:// allowlisted only) *"
                if is_local
                else "CalDAV Server URL (https://) *"
            )
            yield Label(url_label, classes="form-label", markup=False)
            yield Input(
                placeholder="https://caldav.fastmail.com/dav/",
                id="calendar-caldav-url",
                classes="form-input",
            )
            yield Label("Username", classes="form-label", markup=False)
            yield Input(
                placeholder="Username or email (optional)",
                id="calendar-caldav-username",
                classes="form-input",
            )
            password_placeholder = (
                "Masked app password (stored in OS keyring)"
                if is_local
                else "Masked app password (never stored locally)"
            )
            yield Label("App Password", classes="form-label", markup=False)
            yield Input(
                password=True,
                placeholder=password_placeholder,
                id="calendar-caldav-password",
                classes="form-input",
            )
            yield Label("Bearer / OAuth Token", classes="form-label", markup=False)
            yield Input(
                password=True,
                placeholder="Masked token (optional)",
                id="calendar-caldav-token",
                classes="form-input",
            )
            yield Checkbox(
                Content("Verify credentials before creating"),
                value=False,
                compact=True,
                id="calendar-caldav-verify",
                classes="form-checkbox",
            )
            yield Static(
                "",
                id="calendar-caldav-error",
                classes="calendar-modal-error",
                markup=False,
            )
            with HorizontalGroup(classes="dialog-buttons button-group-right"):
                yield Button(
                    "Cancel", id="calendar-caldav-cancel", classes="action-button"
                )
                yield Button(
                    "Add Account",
                    id="calendar-caldav-save",
                    variant="primary",
                    classes="action-button primary",
                )

    def _clear_sensitive_fields(self) -> None:
        """Clear masked secret inputs before dismissal or unmount."""
        for selector in ("#calendar-caldav-password", "#calendar-caldav-token"):
            try:
                self.query_one(selector, Input).value = ""
            except (NoMatches, QueryError):
                pass

    def _snapshot_state(self) -> tuple[str, str, str, str, str, str, bool]:
        return (
            self.query_one("#calendar-caldav-provider", Input).value,
            self.query_one("#calendar-caldav-name", Input).value,
            self.query_one("#calendar-caldav-url", Input).value,
            self.query_one("#calendar-caldav-username", Input).value,
            _hash_presence(self.query_one("#calendar-caldav-password", Input).value),
            _hash_presence(self.query_one("#calendar-caldav-token", Input).value),
            bool(self.query_one("#calendar-caldav-verify", Checkbox).value),
        )

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        self._clear_sensitive_fields()
        self.dismiss_safe_once(None)

    def on_unmount(self) -> None:
        """Ensure credential inputs never linger after modal teardown."""
        self._clear_sensitive_fields()

    def _save(self) -> None:
        provider = self.query_one("#calendar-caldav-provider", Input).value.strip()
        display_name = self.query_one("#calendar-caldav-name", Input).value.strip()
        server_url = self.query_one("#calendar-caldav-url", Input).value.strip()
        username = self.query_one("#calendar-caldav-username", Input).value.strip() or None
        password = self.query_one("#calendar-caldav-password", Input).value or None
        token = self.query_one("#calendar-caldav-token", Input).value or None
        verify = bool(self.query_one("#calendar-caldav-verify", Checkbox).value)

        normalized_url, url_err = _validate_and_normalize_caldav_url(
            server_url, source_mode=self._source_mode
        )
        if url_err is not None or normalized_url is None:
            self._show_error(url_err or "Invalid CalDAV server_url.")
            return
        server_url = normalized_url

        try:
            payload = ExternalCalendarAccountCreateRequest(
                provider=provider or "caldav",
                display_name=display_name,
                server_url=server_url,
                username=username,
                password=password,
                token=token,
                verify_before_create=verify,
            )
        except (PydanticValidationError, ValueError) as exc:
            self._show_error(_format_pydantic_error(exc))
            return

        self._clear_error()
        self._clear_sensitive_fields()
        self.dismiss_safe_once(payload)


class CalDavReauthModal(_CalendarFormModal[CalDavAccountVerifyRequest | None]):
    """Modal for rotating or restoring credentials on a local CalDAV account."""

    SAFE_MODAL_CONTENT = "#calendar-caldav-reauth-modal"
    AUTO_FOCUS = "#calendar-reauth-password"
    _error_selector = "#calendar-reauth-error"
    _cancel_button_id = "calendar-reauth-cancel"
    _save_button_id = "calendar-reauth-save"

    def __init__(
        self,
        account_id: int,
        display_name: str,
        server_url: str | None = None,
        username: str | None = None,
        *,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._account_id = int(account_id)
        self._display_name = display_name
        self._server_url = server_url or ""
        self._username = username or ""

    def compose(self) -> ComposeResult:
        with VerticalScroll(
            id="calendar-caldav-reauth-modal", classes="calendar-modal-dialog"
        ):
            yield Static(
                "Re-authenticate CalDAV Account",
                classes="dialog-title",
                markup=False,
            )
            yield Static(
                f"Account #{self._account_id} · {self._display_name}",
                id="calendar-reauth-info",
                classes="form-description",
                markup=False,
            )
            yield Label(
                "CalDAV Server URL (https://; http:// allowlisted only)",
                classes="form-label",
                markup=False,
            )
            yield Input(
                value=self._server_url,
                placeholder="https://caldav.fastmail.com/dav/",
                id="calendar-reauth-url",
                classes="form-input",
            )
            yield Label("Username", classes="form-label", markup=False)
            yield Input(
                value=self._username,
                placeholder="Username or email (optional)",
                id="calendar-reauth-username",
                classes="form-input",
            )
            yield Label("New App Password", classes="form-label", markup=False)
            yield Input(
                password=True,
                placeholder="Masked app password (stored in OS keyring)",
                id="calendar-reauth-password",
                classes="form-input",
            )
            yield Label("New Bearer / OAuth Token", classes="form-label", markup=False)
            yield Input(
                password=True,
                placeholder="Masked token (optional)",
                id="calendar-reauth-token",
                classes="form-input",
            )
            yield Static(
                "",
                id="calendar-reauth-error",
                classes="calendar-modal-error",
                markup=False,
            )
            with HorizontalGroup(classes="dialog-buttons button-group-right"):
                yield Button(
                    "Cancel", id="calendar-reauth-cancel", classes="action-button"
                )
                yield Button(
                    "Update Credentials",
                    id="calendar-reauth-save",
                    variant="primary",
                    classes="action-button primary",
                )

    def _clear_sensitive_fields(self) -> None:
        """Clear masked secret inputs before dismissal or unmount."""
        for selector in ("#calendar-reauth-password", "#calendar-reauth-token"):
            try:
                self.query_one(selector, Input).value = ""
            except (NoMatches, QueryError):
                pass

    def _snapshot_state(self) -> tuple[str, str, str, str]:
        return (
            self.query_one("#calendar-reauth-url", Input).value,
            self.query_one("#calendar-reauth-username", Input).value,
            _hash_presence(self.query_one("#calendar-reauth-password", Input).value),
            _hash_presence(self.query_one("#calendar-reauth-token", Input).value),
        )

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        self._clear_sensitive_fields()
        self.dismiss_safe_once(None)

    def on_unmount(self) -> None:
        """Ensure credential inputs never linger after modal teardown."""
        self._clear_sensitive_fields()

    def _save(self) -> None:
        raw_url = self.query_one("#calendar-reauth-url", Input).value.strip()
        username = self.query_one("#calendar-reauth-username", Input).value.strip() or None
        password = self.query_one("#calendar-reauth-password", Input).value or None
        token = self.query_one("#calendar-reauth-token", Input).value or None

        normalized_url: str | None = None
        if raw_url:
            normalized_url, url_err = _validate_and_normalize_caldav_url(
                raw_url, source_mode="local"
            )
            if url_err is not None:
                self._show_error(url_err)
                return

        if not password and not token:
            self._show_error("Provide a new app password or bearer token.")
            return

        try:
            payload = CalDavAccountVerifyRequest(
                server_url=normalized_url,
                username=username,
                password=password,
                token=token,
            )
        except (PydanticValidationError, ValueError) as exc:
            self._show_error(_format_pydantic_error(exc))
            return

        self._clear_error()
        self._clear_sensitive_fields()
        self.dismiss_safe_once(payload)


class CalDavBindingModal(
    _CalendarFormModal[ExternalCalendarBindingCreateRequest | None]
):
    """Modal for binding a discovered remote CalDAV calendar to a local or server calendar."""

    SAFE_MODAL_CONTENT = "#calendar-caldav-binding-modal"
    AUTO_FOCUS = "#calendar-binding-calendar"
    _error_selector = "#calendar-binding-error"
    _cancel_button_id = "calendar-binding-cancel"
    _save_button_id = "calendar-binding-save"

    def __init__(
        self,
        *,
        account_id: int,
        remote_calendar_id: str,
        remote_display_name: str | None = None,
        calendars: Sequence[CalendarResponse] = (),
        provider_capabilities: dict[str, Any] | None = None,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self._account_id = int(account_id)
        self._remote_calendar_id = remote_calendar_id
        self._remote_display_name = remote_display_name or ""
        self._calendars = list(calendars)
        self._provider_capabilities = provider_capabilities

    def compose(self) -> ComposeResult:
        with VerticalScroll(
            id="calendar-caldav-binding-modal", classes="calendar-modal-dialog"
        ):
            yield Static("Bind Remote CalDAV Calendar", classes="dialog-title", markup=False)
            yield Static(
                f"Account #{self._account_id} · Remote: "
                f"{self._remote_display_name or self._remote_calendar_id}",
                id="calendar-binding-remote-info",
                classes="form-description",
                markup=False,
            )
            yield Label("Target Calendar *", classes="form-label", markup=False)
            if self._calendars:
                yield Select(
                    [(Content(cal.name), cal.id) for cal in self._calendars],
                    value=self._calendars[0].id,
                    allow_blank=False,
                    id="calendar-binding-calendar",
                    classes="form-select",
                )
            else:
                yield Select(
                    [],
                    allow_blank=True,
                    disabled=True,
                    id="calendar-binding-calendar",
                    classes="form-select calendar-readonly-field",
                )
            yield Label("Remote Display Name", classes="form-label", markup=False)
            yield Input(
                value=self._remote_display_name,
                placeholder="Display name (optional)",
                id="calendar-binding-display-name",
                classes="form-input",
            )
            yield Label("Sync Interval (minutes)", classes="form-label", markup=False)
            yield Input(
                value=str(DEFAULT_SYNC_INTERVAL_MINUTES),
                id="calendar-binding-interval",
                classes="form-input",
            )
            yield Label("Lookback Days", classes="form-label", markup=False)
            yield Input(
                value=str(DEFAULT_SYNC_LOOKBACK_DAYS),
                id="calendar-binding-lookback",
                classes="form-input",
            )
            yield Label("Lookahead Days", classes="form-label", markup=False)
            yield Input(
                value=str(DEFAULT_SYNC_LOOKAHEAD_DAYS),
                id="calendar-binding-lookahead",
                classes="form-input",
            )
            yield Checkbox(
                Content("Enable automatic sync"),
                value=True,
                compact=True,
                id="calendar-binding-enabled",
                classes="form-checkbox",
            )
            yield Static(
                "",
                id="calendar-binding-error",
                classes="calendar-modal-error",
                markup=False,
            )
            with HorizontalGroup(classes="dialog-buttons button-group-right"):
                yield Button(
                    "Cancel", id="calendar-binding-cancel", classes="action-button"
                )
                yield Button(
                    "Bind Calendar",
                    id="calendar-binding-save",
                    variant="primary",
                    classes="action-button primary",
                )

    def _after_form_mount(self) -> None:
        cal_select = self.query_one("#calendar-binding-calendar", Select)
        if cal_select.disabled:
            self.query_one("#calendar-binding-display-name", Input).focus()

    def _snapshot_state(self) -> tuple[Any, ...]:
        cal_val = self.query_one("#calendar-binding-calendar", Select).value
        return (
            None if _is_select_empty(cal_val) else cal_val,
            self.query_one("#calendar-binding-display-name", Input).value,
            self.query_one("#calendar-binding-interval", Input).value,
            self.query_one("#calendar-binding-lookback", Input).value,
            self.query_one("#calendar-binding-lookahead", Input).value,
            bool(self.query_one("#calendar-binding-enabled", Checkbox).value),
        )

    def _save(self) -> None:
        cal_val = self.query_one("#calendar-binding-calendar", Select).value
        if _is_select_empty(cal_val):
            self._show_error("Create a calendar before binding a remote calendar.")
            return
        try:
            interval = int(
                self.query_one("#calendar-binding-interval", Input).value.strip()
            )
            lookback = int(
                self.query_one("#calendar-binding-lookback", Input).value.strip()
            )
            lookahead = int(
                self.query_one("#calendar-binding-lookahead", Input).value.strip()
            )
        except ValueError:
            self._show_error(
                "Sync interval, lookback days, and lookahead days must be integers."
            )
            return

        display_name = (
            self.query_one("#calendar-binding-display-name", Input).value.strip()
            or None
        )
        sync_enabled = bool(self.query_one("#calendar-binding-enabled", Checkbox).value)

        try:
            payload = ExternalCalendarBindingCreateRequest(
                account_id=self._account_id,
                calendar_id=int(cal_val),  # type: ignore[arg-type]
                remote_calendar_id=self._remote_calendar_id,
                remote_display_name=display_name,
                sync_enabled=sync_enabled,
                sync_interval_minutes=interval,
                lookback_days=lookback,
                lookahead_days=lookahead,
                provider_capabilities=self._provider_capabilities,
            )
        except (PydanticValidationError, ValueError) as exc:
            self._show_error(_format_pydantic_error(exc))
            return

        self._clear_error()
        self.dismiss_safe_once(payload)


__all__ = [
    "CalDavAccountModal",
    "CalDavBindingModal",
    "CalDavReauthModal",
    "CalendarAnnotationModal",
    "CalendarCreateModal",
    "CalendarItemModal",
    "CalendarLinksModal",
    "CalendarOccurrenceScopeModal",
    "CalendarReminderModal",
    "CalendarTagsModal",
]
