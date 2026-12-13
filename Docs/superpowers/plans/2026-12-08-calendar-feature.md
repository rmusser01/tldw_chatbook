# Calendar Feature, Interop, and Screen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a dual local + server Calendar subsystem (`Calendar_Interop/`, `tldw_api/`) and a keyboard-first `f10` Calendar TUI screen (`UI/Calendar/`) to `tldw_chatbook` with full wire and behavioral compatibility against `rmusser01/tldw_server#3019`.

**Architecture:** Mirror `Kanban_Interop/` with a dedicated `SQLiteStoreKernel` local database (`calendar.local`), a pure-stdlib recurrence and Agenda/Week expansion engine merging read-only local `SchedulingService` projections, a lazy 33-endpoint `TLDWAPIClient` mixin + policy-gated `ServerCalendarService` + `CalendarScopeService`, and a three-pane `BaseAppScreen` (`CalendarScreen`) with Agenda, Week, Item Inspector, Safe Modals, and server-mode CalDAV Sync management.

**Tech Stack:** Python ≥3.12 (stdlib `datetime.fromisoformat`, `zoneinfo.ZoneInfo`, `sqlite3`), Pydantic v2, `httpx`, Textual 8.x (`$ds-*` design tokens & ADR-161 component patterns), `pytest` / `pytest-asyncio`.

**Spec:** [Docs/superpowers/specs/2026-12-08-calendar-feature-design.md](../specs/2026-12-08-calendar-feature-design.md)
**ADR:** [backlog/decisions/383-calendar-local-server-interop-and-screen.md](../../../backlog/decisions/383-calendar-local-server-interop-and-screen.md)

## Global Constraints

- **Python / Dependency Floor**: Python ≥3.12; **zero new third-party dependencies** (no `python-dateutil`, no `icalendar` — use stdlib `datetime.fromisoformat` + `zoneinfo.ZoneInfo`).
- **PR #3019 Compatibility Target**: Exact route paths, query param encodings (`calendar_ids` repeated), request/response schemas, structured error codes (`item_read_only` 409, `calendar_not_found` 404, `calendar_permission_denied` 403, `calendar_validation_error` 400), `MAX_QUERY_WINDOW_DAYS = 370`, `MAX_EXPANDED_OCCURRENCES = 2000`, and empty-body `calendar_annotations` tag-overlay storage.
- **Storage & Backup (ADR-353 / ADR-126)**: Standalone `SQLiteStoreKernel` store (`_kernel_sqlite_owner = "calendar.local"`, NOT `BaseDB`); `_join_connection_registry(db_path)` for quit-time idle close; schema-only init (zero row seeding in `__init__`); lazy construction (never creates `tldw_chatbook_calendar.db` at boot); registered in `DB/private_sqlite.py` (`calendar.local` + `recovery.operations.calendar`) and `Backup_Recovery/`.
- **Boot Budget (ADR-097)**: `CalendarClientMixin` defers `calendar_schemas` imports (`if TYPE_CHECKING:` + method-local imports) and `tldw_api/__init__.py` exports them lazily via PEP 562; `app.calendar_scope_service` builds lazily under a lock.
- **Design System & Keybindings (ADR-150 / ADR-161 / ADR-299)**: `$ds-*` tokens only (no raw hex); rebuild CSS via `python tldw_chatbook/css/build_css.py`; `markup=False` on all user/provider strings; zero colliding bindings; no terminal-convention chords (`ctrl+c/v/x/d/z/a/r/w`); `ctrl+s` saves inside active form editors only; `SafeModalDismissMixin` + `confirm_quit_discarding_edits` on all form modals; truthful 1:1 `check_action`-gated footer hints; zero repeating `set_interval` timers; `reusable=False`.
- **Security**: CalDAV passwords/tokens use `Input(password=True)`, enforce `server_url.startswith("https://")` client-side, never persist or log secrets; `o` deep-links only to whitelisted internal app targets (`scheduled_task`, `note`, `media`, `conversation`).
- **Testing Rule**: Run targeted `pytest` suites per task — do not run the full repository test suite unless explicitly requested by the user.

---

## File Structure Map

| Responsibility | Path | Action |
|---|---|---|
| Domain constants & errors | `tldw_chatbook/Calendar_Interop/constants.py`, `errors.py` | Create |
| PR #3019 Pydantic schemas | `tldw_chatbook/tldw_api/calendar_schemas.py` | Create |
| Lazy schema exports | `tldw_chatbook/tldw_api/__init__.py` | Modify |
| 33-endpoint HTTP mixin | `tldw_chatbook/tldw_api/calendar_client_mixin.py` | Create |
| API client composition | `tldw_chatbook/tldw_api/client.py` | Modify |
| Local SQLite store & recovery | `tldw_chatbook/Calendar_Interop/local_calendar_db.py`, `recovery.py` | Create |
| Private SQLite & Backup wiring | `tldw_chatbook/DB/private_sqlite.py`, `Backup_Recovery/{inventory,data_groups,sqlite_validation}.py` | Modify |
| Pure-stdlib recurrence & views | `tldw_chatbook/Calendar_Interop/recurrence.py`, `view_service.py` | Create |
| Local, server & scope services | `tldw_chatbook/Calendar_Interop/local_calendar_service.py`, `server_calendar_service.py`, `calendar_scope_service.py`, `__init__.py` | Create |
| Runtime policy contracts | `tldw_chatbook/runtime_policy/{registry,domain_edge_contracts}.py` | Modify |
| Lazy app wiring & routes | `tldw_chatbook/{Constants,app,app_service_wiring}.py`, `UI/Navigation/{shell_destinations,screen_registry}.py` | Modify |
| Schedules deep-link hook | `tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py` | Modify |
| Screen-owned CSS | `tldw_chatbook/css/features/_calendar.tcss`, `css/build_css.py` | Create / Modify |
| Calendar UI models, widgets, modals, sync view, screen | `tldw_chatbook/UI/Calendar/{__init__,calendar_models,calendar_widgets,calendar_modals,calendar_sync_view,calendar_screen}.py` | Create |
| Docs lockstep | `Docs/User_Guide/calendar.md`, `Docs/User_Guide/index.md`, `README.md` | Create / Modify |
| Targeted tests & fixtures | `Tests/Calendar/{fixtures/pr3019_responses,test_local_calendar_db,test_calendar_recurrence_and_views,test_calendar_server_and_scope}.py`, `Tests/UI/{test_calendar_models,test_calendar_modals_and_sync,test_calendar_screen}.py` | Create |
| Governance test updates | `Tests/App/test_boot_no_feature_db_files.py`, `Tests/DB/{test_private_sqlite,test_private_sqlite_inventory,test_private_sqlite_interop_owners}.py`, `Tests/Backup_Recovery/{test_operational_owners,test_lazy_default_owner_discovery}.py`, `Tests/Architecture/test_participants_public_names.py`, `Tests/UI/{css_destination_tour,test_command_palette_shell_routes}.py` | Modify |

---

### Task 1: Domain Constants, Typed Errors, PR #3019 Schemas & Golden Fixtures

**Files:**
- Create: `tldw_chatbook/Calendar_Interop/constants.py`
- Create: `tldw_chatbook/Calendar_Interop/errors.py`
- Create: `tldw_chatbook/tldw_api/calendar_schemas.py`
- Modify: `tldw_chatbook/tldw_api/__init__.py` (add lazy exports for all calendar schema classes)
- Create: `Tests/Calendar/fixtures/pr3019_responses.py`
- Test: `Tests/Calendar/test_calendar_schemas.py`

**Interfaces:**
- Consumes: `tldw_chatbook.tldw_api.notifications_reminders_schemas.ReminderTaskCreateRequest`
- Produces:
  - Constants in `Calendar_Interop.constants`: `CALENDAR_DOMAIN`, `CALENDAR_SYNC_JOB_TYPE`, `DEFAULT_SYNC_INTERVAL_MINUTES = 60`, `MAX_SYNC_INTERVAL_MINUTES = 3700 * 24 * 60`, `DEFAULT_SYNC_LOOKBACK_DAYS = 90`, `DEFAULT_SYNC_LOOKAHEAD_DAYS = 365`, `MAX_QUERY_WINDOW_DAYS = 370`, `MAX_EXPANDED_OCCURRENCES = 2000`, `CALENDAR_SOURCE_OWNER_TLDW = "tldw"`, `CALENDAR_SOURCE_OWNER_PROVIDER = "provider"`, `CALENDAR_SOURCE_OWNER_LINKED_PROJECTION = "linked_projection"`, `CALENDAR_ROLE_OWNER/EDITOR/COMMENTER/VIEWER`.
  - Exceptions in `Calendar_Interop.errors`: `CalendarError`, `CalendarNotFound`, `CalendarItemNotFound`, `CalendarPermissionDenied`, `CalendarReadOnlyError`, `CalendarValidationError`, `CalendarSyncError`, `CalendarRouteDisabledError`, `CalendarRateLimitError`.
  - All 34 Pydantic schemas in `tldw_chatbook.tldw_api.calendar_schemas` matching `tldw_server#3019` (`CalendarCreateRequest`, `CalendarResponse`, `CalendarListResponse`, `CalendarMembershipCreateRequest`, `CalendarMembershipResponse`, `CalendarMembershipListResponse`, `CalendarMembershipDeleteResponse`, `CalendarRecurrenceRequest`, `CalendarRecurrenceResponse`, `CalendarItemCreateRequest`, `CalendarItemUpdateRequest`, `CalendarItemDeleteResponse`, `CalendarItemResponse`, `CalendarAnnotationCreateRequest`, `CalendarLocalTagsUpdateRequest`, `CalendarAnnotationResponse`, `CalendarAnnotationListResponse`, `CalendarLinkCreateRequest`, `CalendarLinkResponse`, `CalendarLinkListResponse`, `CalendarLinkDeleteResponse`, `CalendarItemCopyRequest`, `CalendarViewLinkResponse`, `CalendarViewItemResponse`, `CalendarViewResponse`, `CalendarReminderCreateRequest`, `CalendarScheduledTaskResponse`, `CalendarReminderProjectionResponse`, `CalendarReminderResponse`, `ExternalCalendarAccountCreateRequest`, `CalDavAccountVerifyRequest`, `CalDavAccountVerifyResponse`, `CalDavAccountMutationResponse`, `ExternalCalendarAccountResponse`, `ExternalCalendarAccountListResponse`, `ExternalCalendarDiscoveryItem`, `ExternalCalendarDiscoveryResponse`, `ExternalCalendarBindingCreateRequest`, `ExternalCalendarBindingUpdateRequest`, `ExternalCalendarBindingResponse`, `ExternalCalendarBindingListResponse`, `CalendarSyncEventResponse`, `CalendarSyncEventListResponse`, `CalendarSyncTriggerRequest`, `CalendarSyncTriggerResponse`).

- [ ] **Step 1: Write the failing test and PR #3019 golden response fixtures**

Create `Tests/Calendar/fixtures/pr3019_responses.py`:

```python
"""Golden response payloads matching rmusser01/tldw_server#3019."""

from __future__ import annotations

CALENDAR_RESPONSE = {
    "id": 1,
    "tenant_id": "default",
    "owner_user_id": 7,
    "org_id": None,
    "name": "Personal",
    "description": "Primary calendar",
    "color": "#3b82f6",
    "timezone": "America/Los_Angeles",
    "visibility": "private",
    "default_reminder_policy": {"minutes_before": 15},
    "rbac_policy_ref": None,
    "archived_at": None,
    "created_at": "2026-12-01T10:00:00+00:00",
    "updated_at": "2026-12-01T10:00:00+00:00",
}

CALENDAR_ITEM_RESPONSE = {
    "id": 10,
    "calendar_id": 1,
    "kind": "event",
    "source_owner": "tldw",
    "provider_owned": False,
    "title": "Design Review",
    "description": "Walk through calendar contract",
    "location": "Room 4",
    "start_at": "2026-12-08T17:00:00+00:00",
    "end_at": "2026-12-08T18:00:00+00:00",
    "due_at": None,
    "timezone": "America/Los_Angeles",
    "all_day": False,
    "status": "confirmed",
    "local_tags": ["architecture"],
    "metadata": {"priority": "high"},
    "external_binding_id": None,
    "source_uid": None,
    "source_etag": None,
    "source_ctag": None,
    "source_updated_at": None,
    "copied_from_item_id": None,
    "linked_projection_type": None,
    "linked_projection_id": None,
    "deleted_at": None,
    "remote_deleted_at": None,
    "created_at": "2026-12-01T10:00:00+00:00",
    "updated_at": "2026-12-01T10:00:00+00:00",
    "recurrence": {
        "id": 3,
        "calendar_item_id": 10,
        "rrule": "FREQ=WEEKLY;BYDAY=TU",
        "rdate": None,
        "exdate": ["2026-12-22T17:00:00+00:00"],
        "timezone": "America/Los_Angeles",
        "created_at": "2026-12-01T10:00:00+00:00",
        "updated_at": "2026-12-01T10:00:00+00:00",
    },
}

CALENDAR_VIEW_RESPONSE = {
    "start_at": "2026-12-07T00:00:00+00:00",
    "end_at": "2026-12-14T00:00:00+00:00",
    "partial": True,
    "warnings": ["Occurrence expansion reached limit of 2000 items"],
    "items": [
        {
            "id": "calendar_item:10:occurrence:0:2026-12-08T17:00:00+00:00",
            "title": "Design Review",
            "kind": "event",
            "source_owner": "tldw",
            "start_at": "2026-12-08T17:00:00+00:00",
            "end_at": "2026-12-08T18:00:00+00:00",
            "due_at": None,
            "calendar_id": 1,
            "calendar_item_id": 10,
            "description": "Walk through calendar contract",
            "location": "Room 4",
            "all_day": False,
            "status": "confirmed",
            "local_tags": ["architecture", "focus"],
            "read_only_reason": None,
            "recurrence_id": 3,
            "occurrence_index": 0,
            "link": None,
            "links": [
                {
                    "id": 5,
                    "calendar_item_id": 10,
                    "target_type": "note",
                    "target_id": "note-42",
                    "label": "Spec Notes",
                    "url": None,
                    "metadata": {},
                    "created_at": "2026-12-01T10:00:00+00:00",
                    "updated_at": "2026-12-01T10:00:00+00:00",
                }
            ],
            "metadata": {"timezone": "America/Los_Angeles"},
        },
        {
            "id": "calendar_item:20",
            "title": "Fastmail Dentist",
            "kind": "event",
            "source_owner": "provider",
            "start_at": "2026-12-09T15:00:00+00:00",
            "end_at": "2026-12-09T16:00:00+00:00",
            "due_at": None,
            "calendar_id": 1,
            "calendar_item_id": 20,
            "description": None,
            "location": "Downtown",
            "all_day": False,
            "status": "confirmed",
            "local_tags": [],
            "read_only_reason": "provider",
            "recurrence_id": None,
            "occurrence_index": None,
            "link": None,
            "links": [],
            "metadata": {"timezone": "America/Los_Angeles", "item_start_at": "2026-12-09T15:00:00+00:00"},
        },
        {
            "id": "projection:scheduled_task:rem-1",
            "title": "Daily Digest",
            "kind": "event",
            "source_owner": "linked_projection",
            "start_at": "2026-12-08T16:00:00+00:00",
            "end_at": None,
            "due_at": None,
            "calendar_id": None,
            "calendar_item_id": None,
            "description": "Morning digest",
            "location": None,
            "all_day": False,
            "status": "scheduled",
            "local_tags": [],
            "read_only_reason": "linked_projection",
            "recurrence_id": None,
            "occurrence_index": None,
            "link": {
                "target_type": "scheduled_task",
                "target_id": "rem-1",
                "label": "Every day at 08:00",
                "url": "/schedules",
                "metadata": {"primitive": "reminder", "edit_mode": "managed", "source_ref": "rem-1"},
            },
            "links": [],
            "metadata": {"enabled": True, "timezone": "UTC", "last_run_at": None},
        },
    ],
}

CALENDAR_REMINDER_RESPONSE = {
    "calendar_item_id": 10,
    "scheduled_task": {
        "id": "rem-99",
        "title": "Prep for Design Review",
        "primitive": "reminder",
        "enabled": True,
        "next_run_at": "2026-12-08T16:45:00+00:00",
        "timezone": "UTC",
        "status": "scheduled",
    },
    "projection": {
        "source_owner": "linked_projection",
        "link_type": "calendar_item",
        "link_id": "10",
        "next_run_at": "2026-12-08T16:45:00+00:00",
    },
}

EXTERNAL_ACCOUNT_RESPONSE = {
    "id": 4,
    "tenant_id": "default",
    "user_id": 7,
    "provider": "caldav",
    "display_name": "Fastmail Personal",
    "account_metadata": {"server_url": "https://caldav.fastmail.com/dav/calendars/user/me/"},
    "status": "active",
    "revoked_at": None,
    "deleted_at": None,
    "created_at": "2026-12-01T10:00:00+00:00",
    "updated_at": "2026-12-01T10:00:00+00:00",
}

EXTERNAL_BINDING_RESPONSE = {
    "id": 8,
    "account_id": 4,
    "calendar_id": 1,
    "remote_calendar_id": "https://caldav.fastmail.com/dav/calendars/user/me/default/",
    "remote_display_name": "Default",
    "sync_enabled": True,
    "sync_interval_minutes": 60,
    "lookback_days": 90,
    "lookahead_days": 365,
    "provider_capabilities": {"read_only": True},
    "sync_cursor": "ctag-1",
    "last_sync_at": "2026-12-08T12:00:00+00:00",
    "next_scan_at": "2026-12-08T13:00:00+00:00",
    "last_error": None,
    "disabled_at": None,
    "deleted_at": None,
    "created_at": "2026-12-01T10:00:00+00:00",
    "updated_at": "2026-12-08T12:00:00+00:00",
}

SYNC_EVENT_RESPONSE = {
    "id": 12,
    "binding_id": 8,
    "account_id": 4,
    "event_type": "sync",
    "status": "succeeded",
    "started_at": "2026-12-08T11:59:50+00:00",
    "finished_at": "2026-12-08T12:00:00+00:00",
    "items_seen": 14,
    "items_upserted": 2,
    "items_tombstoned": 0,
    "error_message": None,
    "metadata": {"reason": "manual"},
    "created_at": "2026-12-08T12:00:00+00:00",
}
```

Create `Tests/Calendar/test_calendar_schemas.py`:

```python
"""Contract tests for PR #3019 Calendar API schemas and domain errors."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from Tests.Calendar.fixtures.pr3019_responses import (
    CALENDAR_ITEM_RESPONSE,
    CALENDAR_REMINDER_RESPONSE,
    CALENDAR_RESPONSE,
    CALENDAR_VIEW_RESPONSE,
    EXTERNAL_ACCOUNT_RESPONSE,
    EXTERNAL_BINDING_RESPONSE,
    SYNC_EVENT_RESPONSE,
)
from tldw_chatbook.Calendar_Interop.constants import (
    MAX_EXPANDED_OCCURRENCES,
    MAX_QUERY_WINDOW_DAYS,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarError,
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarPermissionDenied,
    CalendarRateLimitError,
    CalendarReadOnlyError,
    CalendarRouteDisabledError,
    CalendarSyncError,
    CalendarValidationError,
)
from tldw_chatbook.tldw_api import (
    CalendarCreateRequest,
    CalendarItemCreateRequest,
    CalendarItemResponse,
    CalendarItemUpdateRequest,
    CalendarReminderCreateRequest,
    CalendarReminderResponse,
    CalendarResponse,
    CalendarSyncEventResponse,
    CalendarViewResponse,
    ExternalCalendarAccountResponse,
    ExternalCalendarBindingResponse,
    ExternalCalendarBindingUpdateRequest,
)


def test_pr3019_golden_payloads_validate():
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    item = CalendarItemResponse.model_validate(CALENDAR_ITEM_RESPONSE)
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    reminder = CalendarReminderResponse.model_validate(CALENDAR_REMINDER_RESPONSE)
    account = ExternalCalendarAccountResponse.model_validate(EXTERNAL_ACCOUNT_RESPONSE)
    binding = ExternalCalendarBindingResponse.model_validate(EXTERNAL_BINDING_RESPONSE)
    sync_event = CalendarSyncEventResponse.model_validate(SYNC_EVENT_RESPONSE)

    assert cal.timezone == "America/Los_Angeles"
    assert item.recurrence is not None and item.recurrence.rrule == "FREQ=WEEKLY;BYDAY=TU"
    assert view.partial is True and len(view.items) == 3
    assert reminder.scheduled_task.id == "rem-99"
    assert account.provider == "caldav"
    assert binding.lookback_days == 90
    assert sync_event.items_upserted == 2


def test_item_create_requires_kind_specific_times():
    with pytest.raises(ValidationError):
        CalendarItemCreateRequest(calendar_id=1, kind="event", title="Missing start")
    with pytest.raises(ValidationError):
        CalendarItemCreateRequest(calendar_id=1, kind="todo", title="Missing due or start")
    todo = CalendarItemCreateRequest(
        calendar_id=1, kind="todo", title="File taxes", due_at="2026-12-10T18:00:00Z"
    )
    assert todo.due_at == "2026-12-10T18:00:00Z"


def test_item_update_forbids_null_required_fields_and_preserves_unset():
    with pytest.raises(ValidationError):
        CalendarItemUpdateRequest(title=None)
    patch = CalendarItemUpdateRequest(title="Renamed")
    dumped = patch.model_dump(exclude_unset=True)
    assert dumped == {"title": "Renamed"}
    assert "recurrence" not in dumped


def test_binding_update_allows_null_interval_but_rejects_null_lookback():
    manual = ExternalCalendarBindingUpdateRequest(sync_interval_minutes=None)
    assert "sync_interval_minutes" in manual.model_fields_set
    with pytest.raises(ValidationError):
        ExternalCalendarBindingUpdateRequest(lookback_days=None)


def test_reminder_create_inherits_reminder_validation_and_bounds():
    req = CalendarReminderCreateRequest(
        calendar_item_id=10,
        title="Heads up",
        schedule_kind="one_time",
        run_at="2026-12-08T16:45:00Z",
    )
    assert req.calendar_item_id == 10
    assert MAX_QUERY_WINDOW_DAYS == 370
    assert MAX_EXPANDED_OCCURRENCES == 2000


def test_calendar_error_hierarchy_and_extra_forbid():
    for cls in (
        CalendarNotFound,
        CalendarItemNotFound,
        CalendarPermissionDenied,
        CalendarReadOnlyError,
        CalendarValidationError,
        CalendarSyncError,
        CalendarRouteDisabledError,
        CalendarRateLimitError,
    ):
        assert issubclass(cls, CalendarError)
    with pytest.raises(ValidationError):
        CalendarCreateRequest(name="Work", unexpected_field=True)  # type: ignore[call-arg]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/Calendar/test_calendar_schemas.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.Calendar_Interop'`

- [ ] **Step 3: Implement `constants.py`, `errors.py`, `tldw_api/calendar_schemas.py`, and lazy exports in `tldw_api/__init__.py`**

Create `tldw_chatbook/Calendar_Interop/constants.py`:

```python
"""Calendar domain constants matching tldw_server#3019."""

from __future__ import annotations

CALENDAR_DOMAIN = "calendar"
CALENDAR_SYNC_JOB_TYPE = "calendar_sync"

DEFAULT_SYNC_INTERVAL_MINUTES = 60
MAX_SYNC_INTERVAL_MINUTES = 3700 * 24 * 60
DEFAULT_SYNC_LOOKBACK_DAYS = 90
DEFAULT_SYNC_LOOKAHEAD_DAYS = 365
MAX_QUERY_WINDOW_DAYS = 370
MAX_EXPANDED_OCCURRENCES = 2000

CALENDAR_SOURCE_OWNER_TLDW = "tldw"
CALENDAR_SOURCE_OWNER_PROVIDER = "provider"
CALENDAR_SOURCE_OWNER_LINKED_PROJECTION = "linked_projection"

CALENDAR_ROLE_OWNER = "owner"
CALENDAR_ROLE_EDITOR = "editor"
CALENDAR_ROLE_COMMENTER = "commenter"
CALENDAR_ROLE_VIEWER = "viewer"

LOCAL_TENANT_ID = "local"
LOCAL_OWNER_USER_ID = 1
```

Create `tldw_chatbook/Calendar_Interop/errors.py`:

```python
"""Typed Calendar domain exceptions."""

from __future__ import annotations


class CalendarError(Exception):
    """Base error for local and server Calendar operations."""


class CalendarNotFound(CalendarError):
    """Raised when a calendar, external account, or external binding is missing."""


class CalendarItemNotFound(CalendarError):
    """Raised when a calendar item or link is missing."""


class CalendarPermissionDenied(CalendarError):
    """Raised when the actor lacks permission or role scope."""


class CalendarReadOnlyError(CalendarError):
    """Raised when attempting to mutate a provider-owned or projected item."""


class CalendarValidationError(CalendarError):
    """Raised on invalid Calendar input, recurrence rule, timezone, or query window."""


class CalendarSyncError(CalendarError):
    """Raised on external CalDAV account/binding/sync failures."""


class CalendarRouteDisabledError(CalendarError):
    """Raised when the companion server has not enabled the opt-in /api/v1/calendar route."""


class CalendarRateLimitError(CalendarError):
    """Raised when the companion server returns HTTP 429 for a Calendar endpoint."""
```

Create `tldw_chatbook/tldw_api/calendar_schemas.py`:

```python
"""Pydantic schemas for the tldw_server /api/v1/calendar surface (PR #3019 parity)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tldw_chatbook.Calendar_Interop.constants import (
    CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
    DEFAULT_SYNC_INTERVAL_MINUTES,
    MAX_SYNC_INTERVAL_MINUTES,
)
from tldw_chatbook.tldw_api.notifications_reminders_schemas import (
    ReminderTaskCreateRequest,
)

CalendarItemKind = Literal["event", "todo"]
CalendarRole = Literal["owner", "editor", "commenter", "viewer"]
CalendarPrincipalType = Literal["user", "org_role"]
CalendarSourceOwner = Literal["tldw", "provider", "linked_projection"]


def _validate_iso_temporal(value: str) -> None:
    try:
        if "T" in value or "t" in value or " " in value:
            datetime.fromisoformat(value)
        else:
            date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date or timestamp: {value}") from exc


class CalendarCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=200)
    description: str | None = None
    color: str | None = Field(default=None, max_length=64)
    timezone: str = Field(default="UTC", min_length=1, max_length=128)
    org_id: int | None = None
    visibility: str = Field(default="private", min_length=1, max_length=64)
    default_reminder_policy: dict[str, Any] | None = None
    rbac_policy_ref: str | None = None

    @model_validator(mode="after")
    def _validate_timezone(self) -> CalendarCreateRequest:
        try:
            ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unsupported calendar timezone: {self.timezone}") from exc
        return self


class CalendarResponse(BaseModel):
    id: int
    tenant_id: str
    owner_user_id: int
    org_id: int | None = None
    name: str
    description: str | None = None
    color: str | None = None
    timezone: str
    visibility: str
    default_reminder_policy: dict[str, Any] | None = None
    rbac_policy_ref: str | None = None
    archived_at: str | None = None
    created_at: str
    updated_at: str


class CalendarListResponse(BaseModel):
    items: list[CalendarResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarMembershipCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    principal_type: CalendarPrincipalType
    principal_id: str = Field(..., min_length=1, max_length=200)
    role: CalendarRole


class CalendarMembershipResponse(BaseModel):
    id: int
    calendar_id: int
    principal_type: str
    principal_id: str
    role: str
    created_at: str
    updated_at: str


class CalendarMembershipListResponse(BaseModel):
    items: list[CalendarMembershipResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarMembershipDeleteResponse(BaseModel):
    removed: int = Field(..., ge=0)


class CalendarRecurrenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rrule: str | None = None
    rdate: list[str] | None = None
    exdate: list[str] | None = None
    timezone: str | None = None

    @model_validator(mode="after")
    def _validate_fields(self) -> CalendarRecurrenceRequest:
        if self.timezone:
            try:
                ZoneInfo(self.timezone)
            except ZoneInfoNotFoundError as exc:
                raise ValueError(f"Unsupported recurrence timezone: {self.timezone}") from exc
        for raw in [*(self.rdate or []), *(self.exdate or [])]:
            _validate_iso_temporal(raw)
        return self


class CalendarRecurrenceResponse(BaseModel):
    id: int
    calendar_item_id: int
    rrule: str | None = None
    rdate: list[str] | None = None
    exdate: list[str] | None = None
    timezone: str | None = None
    created_at: str
    updated_at: str


class CalendarItemCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calendar_id: int
    kind: CalendarItemKind
    title: str = Field(..., min_length=1, max_length=500)
    description: str | None = None
    location: str | None = None
    start_at: str | None = None
    end_at: str | None = None
    due_at: str | None = None
    timezone: str | None = None
    all_day: bool = False
    status: str = Field(default="confirmed", min_length=1, max_length=64)
    local_tags: list[str] | None = None
    metadata: dict[str, Any] | None = None
    recurrence: CalendarRecurrenceRequest | None = None

    @model_validator(mode="after")
    def _validate_item_time(self) -> CalendarItemCreateRequest:
        if self.kind == "event" and not self.start_at:
            raise ValueError("Calendar events require start_at")
        if self.kind == "todo" and not (self.start_at or self.due_at):
            raise ValueError("Calendar todos require due_at or start_at")
        if self.timezone:
            try:
                ZoneInfo(self.timezone)
            except ZoneInfoNotFoundError as exc:
                raise ValueError(f"Unsupported calendar timezone: {self.timezone}") from exc
        return self


class CalendarItemUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: CalendarItemKind | None = None
    title: str | None = Field(default=None, min_length=1, max_length=500)
    description: str | None = None
    location: str | None = None
    start_at: str | None = None
    end_at: str | None = None
    due_at: str | None = None
    timezone: str | None = None
    all_day: bool | None = None
    status: str | None = Field(default=None, min_length=1, max_length=64)
    local_tags: list[str] | None = None
    metadata: dict[str, Any] | None = None
    recurrence: CalendarRecurrenceRequest | None = None

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> CalendarItemUpdateRequest:
        for name in ("kind", "title", "all_day", "status"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"Calendar {name} cannot be null")
        if self.timezone:
            try:
                ZoneInfo(self.timezone)
            except ZoneInfoNotFoundError as exc:
                raise ValueError(f"Unsupported calendar timezone: {self.timezone}") from exc
        return self


class CalendarItemDeleteResponse(BaseModel):
    deleted: bool


class CalendarItemResponse(BaseModel):
    id: int
    calendar_id: int
    kind: str
    source_owner: CalendarSourceOwner | str
    provider_owned: bool
    title: str
    description: str | None = None
    location: str | None = None
    start_at: str | None = None
    end_at: str | None = None
    due_at: str | None = None
    timezone: str | None = None
    all_day: bool
    status: str
    local_tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    external_binding_id: int | None = None
    source_uid: str | None = None
    source_etag: str | None = None
    source_ctag: str | None = None
    source_updated_at: str | None = None
    copied_from_item_id: int | None = None
    linked_projection_type: str | None = None
    linked_projection_id: str | None = None
    deleted_at: str | None = None
    remote_deleted_at: str | None = None
    created_at: str
    updated_at: str
    recurrence: CalendarRecurrenceResponse | None = None


class CalendarAnnotationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body: str = Field(..., min_length=1)
    tags: list[str] | None = None


class CalendarLocalTagsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tags: list[str] = Field(default_factory=list)


class CalendarAnnotationResponse(BaseModel):
    id: int
    calendar_item_id: int
    author_user_id: int
    body: str
    tags: list[str] = Field(default_factory=list)
    deleted_at: str | None = None
    created_at: str
    updated_at: str


class CalendarAnnotationListResponse(BaseModel):
    items: list[CalendarAnnotationResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarLinkCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_type: str = Field(..., min_length=1, max_length=100)
    target_id: str = Field(..., min_length=1, max_length=300)
    label: str | None = None
    url: str | None = None
    metadata: dict[str, Any] | None = None


class CalendarLinkResponse(BaseModel):
    id: int
    calendar_item_id: int
    target_type: str
    target_id: str
    label: str | None = None
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class CalendarLinkListResponse(BaseModel):
    items: list[CalendarLinkResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarLinkDeleteResponse(BaseModel):
    removed: int = Field(..., ge=0)


class CalendarItemCopyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_calendar_id: int | None = None
    title: str | None = Field(default=None, min_length=1, max_length=500)


class CalendarViewLinkResponse(BaseModel):
    target_type: str
    target_id: str
    label: str | None = None
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CalendarViewItemResponse(BaseModel):
    id: str
    title: str
    kind: CalendarItemKind | str
    source_owner: str
    start_at: str | None = None
    end_at: str | None = None
    due_at: str | None = None
    calendar_id: int | None = None
    calendar_item_id: int | None = None
    description: str | None = None
    location: str | None = None
    all_day: bool = False
    status: str | None = None
    local_tags: list[str] = Field(default_factory=list)
    read_only_reason: str | None = None
    recurrence_id: int | None = None
    occurrence_index: int | None = None
    link: CalendarViewLinkResponse | None = None
    links: list[CalendarLinkResponse] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CalendarViewResponse(BaseModel):
    start_at: str
    end_at: str
    items: list[CalendarViewItemResponse] = Field(default_factory=list)
    partial: bool = False
    warnings: list[str] = Field(default_factory=list)


class CalendarReminderCreateRequest(ReminderTaskCreateRequest):
    calendar_item_id: int


class CalendarScheduledTaskResponse(BaseModel):
    """Forward-compatible mirror of tldw_server's control-plane ScheduledTask."""

    model_config = ConfigDict(extra="allow")

    id: str
    title: str
    primitive: str | None = None
    description: str | None = None
    enabled: bool = True
    next_run_at: str | None = None
    last_run_at: str | None = None
    timezone: str | None = None
    status: str | None = None
    schedule_summary: str | None = None
    manage_url: str | None = None


class CalendarReminderProjectionResponse(BaseModel):
    source_owner: Literal["linked_projection"] = CALENDAR_SOURCE_OWNER_LINKED_PROJECTION
    link_type: Literal["calendar_item"] = "calendar_item"
    link_id: str
    next_run_at: str | None = None


class CalendarReminderResponse(BaseModel):
    calendar_item_id: int
    scheduled_task: CalendarScheduledTaskResponse
    projection: CalendarReminderProjectionResponse


class ExternalCalendarAccountCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(..., min_length=1, max_length=100)
    display_name: str = Field(..., min_length=1, max_length=200)
    server_url: str | None = Field(default=None, max_length=2048)
    username: str | None = Field(default=None, max_length=500)
    password: str | None = Field(default=None, max_length=2000)
    token: str | None = Field(default=None, max_length=4000)
    secret_ref: str | None = None
    account_metadata: dict[str, Any] | None = None
    verify_before_create: bool = False


class CalDavAccountVerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server_url: str | None = Field(default=None, max_length=2048)
    username: str | None = Field(default=None, max_length=500)
    password: str | None = Field(default=None, max_length=2000)
    token: str | None = Field(default=None, max_length=4000)


class CalDavAccountVerifyResponse(BaseModel):
    account_id: int
    verified: bool
    status: str | None = None
    error: str | None = None


class CalDavAccountMutationResponse(BaseModel):
    revoked: bool | None = None
    deleted: bool | None = None


class ExternalCalendarAccountResponse(BaseModel):
    id: int
    tenant_id: str
    user_id: int
    provider: str
    display_name: str
    account_metadata: dict[str, Any] | None = None
    status: str
    revoked_at: str | None = None
    deleted_at: str | None = None
    created_at: str
    updated_at: str


class ExternalCalendarAccountListResponse(BaseModel):
    items: list[ExternalCalendarAccountResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class ExternalCalendarDiscoveryItem(BaseModel):
    remote_calendar_id: str
    remote_display_name: str | None = None
    provider_capabilities: dict[str, Any] | None = None


class ExternalCalendarDiscoveryResponse(BaseModel):
    items: list[ExternalCalendarDiscoveryItem] = Field(default_factory=list)


class ExternalCalendarBindingCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_id: int
    calendar_id: int
    remote_calendar_id: str = Field(..., min_length=1, max_length=500)
    remote_display_name: str | None = None
    sync_enabled: bool = True
    sync_interval_minutes: int | None = Field(
        default=DEFAULT_SYNC_INTERVAL_MINUTES, ge=1, le=MAX_SYNC_INTERVAL_MINUTES
    )
    lookback_days: int = Field(default=90, ge=0, le=3700)
    lookahead_days: int = Field(default=365, ge=0, le=3700)
    provider_capabilities: dict[str, Any] | None = None


class ExternalCalendarBindingUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sync_enabled: bool | None = None
    sync_interval_minutes: int | None = Field(
        default=None, ge=1, le=MAX_SYNC_INTERVAL_MINUTES
    )
    lookback_days: int | None = Field(default=None, ge=0, le=3700)
    lookahead_days: int | None = Field(default=None, ge=0, le=3700)
    provider_capabilities: dict[str, Any] | None = None

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> ExternalCalendarBindingUpdateRequest:
        for name in ("sync_enabled", "lookback_days", "lookahead_days"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"Calendar binding {name} cannot be null")
        return self


class ExternalCalendarBindingResponse(BaseModel):
    id: int
    account_id: int
    calendar_id: int
    remote_calendar_id: str
    remote_display_name: str | None = None
    sync_enabled: bool
    sync_interval_minutes: int | None = None
    lookback_days: int
    lookahead_days: int
    provider_capabilities: dict[str, Any] | None = None
    sync_cursor: str | None = None
    last_sync_at: str | None = None
    next_scan_at: str | None = None
    last_error: str | None = None
    disabled_at: str | None = None
    deleted_at: str | None = None
    created_at: str
    updated_at: str


class ExternalCalendarBindingListResponse(BaseModel):
    items: list[ExternalCalendarBindingResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarSyncEventResponse(BaseModel):
    id: int
    binding_id: int | None = None
    account_id: int | None = None
    event_type: str
    status: str
    started_at: str | None = None
    finished_at: str | None = None
    items_seen: int
    items_upserted: int
    items_tombstoned: int
    error_message: str | None = None
    metadata: dict[str, Any] | None = None
    created_at: str


class CalendarSyncEventListResponse(BaseModel):
    items: list[CalendarSyncEventResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarSyncTriggerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="manual", min_length=1, max_length=64)
    window_start: str | None = Field(default=None, min_length=1, max_length=64)
    window_end: str | None = Field(default=None, min_length=1, max_length=64)


class CalendarSyncTriggerResponse(BaseModel):
    binding_id: int
    queued: bool = False
    status: str
    job_id: int | None = None
    idempotency_key: str | None = None
```

Register all exported calendar schema names in `tldw_chatbook/tldw_api/__init__.py` (`__all__` and `_LAZY_EXPORTS` / submodule table mapping `"calendar_schemas"`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest Tests/Calendar/test_calendar_schemas.py -v`
Expected: PASS (all 6 tests green)

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/constants.py tldw_chatbook/Calendar_Interop/errors.py tldw_chatbook/tldw_api/calendar_schemas.py tldw_chatbook/tldw_api/__init__.py Tests/Calendar/fixtures/pr3019_responses.py Tests/Calendar/test_calendar_schemas.py
git commit -m "feat(calendar): add domain constants, errors, and PR #3019 API schemas"
```

---

### Task 2: `LocalCalendarDB` (`SQLiteStoreKernel`) & `Backup_Recovery` / `private_sqlite` Registration

**Files:**
- Create: `tldw_chatbook/Calendar_Interop/local_calendar_db.py`
- Create: `tldw_chatbook/Calendar_Interop/recovery.py`
- Modify: `tldw_chatbook/DB/private_sqlite.py` (add `"calendar.local"` and `"recovery.operations.calendar"` policies)
- Modify: `tldw_chatbook/Backup_Recovery/inventory.py` (register `"calendar.local"`)
- Modify: `tldw_chatbook/Backup_Recovery/data_groups.py` (register `"calendar.local"` beside `"kanban.local"`)
- Modify: `tldw_chatbook/Backup_Recovery/sqlite_validation.py:49,76,1365` (import `calendar` adapter, add to factory tuple, add `elif owner_id == "calendar.local":` version query)
- Modify: `Tests/DB/test_private_sqlite.py`, `Tests/DB/test_private_sqlite_inventory.py`, `Tests/DB/test_private_sqlite_interop_owners.py`, `Tests/Backup_Recovery/test_operational_owners.py`, `Tests/Backup_Recovery/test_lazy_default_owner_discovery.py`, `Tests/Architecture/test_participants_public_names.py`
- Test: `Tests/Calendar/test_local_calendar_db.py`

**Interfaces:**
- Consumes: `SQLiteStoreKernel` (`tldw_chatbook.DB.store_kernel`), `declare_store` (`tldw_chatbook.Backup_Recovery.participants`), `Calendar_Interop.constants`, `Calendar_Interop.errors`
- Produces:
  - Row dataclasses in `local_calendar_db.py`: `CalendarRow`, `CalendarMembershipRow`, `CalendarItemRow`, `CalendarRecurrenceRow`, `CalendarAnnotationRow`, `CalendarLinkRow`.
  - `LocalCalendarDB(SQLiteStoreKernel)` decorated with `@declare_store("calendar.local")` exposing:
    - `create_calendar(...) -> CalendarRow`, `get_calendar(calendar_id) -> CalendarRow`, `list_calendars(include_archived=False) -> list[CalendarRow]`
    - `upsert_membership(...) -> CalendarMembershipRow`, `list_memberships(calendar_id) -> list[CalendarMembershipRow]`, `delete_membership(calendar_id, principal_type, principal_id) -> int`
    - `create_item(...) -> CalendarItemRow`, `get_item(item_id, include_deleted=False) -> CalendarItemRow`, `update_item(item_id, updates: dict[str, Any]) -> CalendarItemRow`, `soft_delete_item(item_id) -> bool`, `list_items_in_window(calendar_ids, window_start, window_end, include_provider_tombstones=False) -> list[CalendarItemRow]`
    - `upsert_recurrence(calendar_item_id, ...) -> CalendarRecurrenceRow`, `delete_recurrence(calendar_item_id) -> int`, `list_recurrences_for_items(item_ids) -> dict[int, CalendarRecurrenceRow]`
    - `create_annotation(calendar_item_id, author_user_id, body, tags=None) -> CalendarAnnotationRow`, `list_annotations(calendar_item_id, include_tag_overlays=False) -> list[CalendarAnnotationRow]`, `set_actor_local_tags(calendar_item_id, author_user_id, tags: list[str]) -> CalendarAnnotationRow`, `list_tag_overlays_for_items(item_ids, author_user_id) -> dict[int, list[CalendarAnnotationRow]]`
    - `create_link(calendar_item_id, target_type, target_id, label=None, url=None, metadata=None) -> CalendarLinkRow`, `list_links(calendar_item_id) -> list[CalendarLinkRow]`, `list_links_for_items(item_ids) -> dict[int, list[CalendarLinkRow]]`, `delete_link(calendar_item_id, link_id) -> int`
  - `Calendar_Interop.recovery.recovery_adapters() -> tuple[OwnerAdapter, ...]`

- [ ] **Step 1: Write the failing DB and recovery tests**

Create `Tests/Calendar/test_local_calendar_db.py`:

```python
"""Tests for LocalCalendarDB (SQLiteStoreKernel + PR #3019 schema + recovery)."""

from __future__ import annotations

import pytest

from tldw_chatbook.Calendar_Interop.errors import CalendarItemNotFound, CalendarNotFound
from tldw_chatbook.Calendar_Interop.local_calendar_db import LocalCalendarDB
from tldw_chatbook.Calendar_Interop.recovery import recovery_adapters


def test_open_is_side_effect_free_and_passes_foreign_key_check(tmp_path):
    db_path = tmp_path / "tldw_chatbook_calendar.db"
    db = LocalCalendarDB(db_path)
    try:
        assert db.list_calendars() == []
        with db.transaction() as conn:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            row = conn.execute(
                "SELECT value FROM local_calendar_schema_meta WHERE key='schema_version'"
            ).fetchone()
            assert row["value"] == "1"
    finally:
        db.close()


def test_crud_recurrence_annotations_tag_overlays_and_links(tmp_path):
    db = LocalCalendarDB(tmp_path / "cal.db")
    try:
        cal = db.create_calendar(name="Personal", timezone="America/Los_Angeles")
        item = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Weekly Sync",
            start_at="2026-12-08T17:00:00+00:00",
            end_at="2026-12-08T18:00:00+00:00",
            timezone="America/Los_Angeles",
            local_tags=["team"],
        )
        rec = db.upsert_recurrence(
            item.id, rrule="FREQ=WEEKLY;BYDAY=TU", exdate=["2026-12-22T17:00:00+00:00"]
        )
        assert db.list_recurrences_for_items([item.id])[item.id].id == rec.id

        # Empty-body tag overlay stays separate from authored annotations
        db.set_actor_local_tags(item.id, author_user_id=1, tags=["focus", "team"])
        note = db.create_annotation(item.id, author_user_id=1, body="Bring metrics", tags=["q4"])
        authored = db.list_annotations(item.id)
        assert [a.id for a in authored] == [note.id]
        overlays = db.list_tag_overlays_for_items([item.id], author_user_id=1)
        assert len(overlays[item.id]) == 1 and overlays[item.id][0].body == ""

        link = db.create_link(item.id, target_type="note", target_id="n-1", label="Agenda")
        assert len(db.list_links(item.id)) == 1
        assert db.delete_link(item.id, link.id) == 1
        assert db.list_links(item.id) == []

        assert db.soft_delete_item(item.id) is True
        with pytest.raises(CalendarItemNotFound):
            db.get_item(item.id)
    finally:
        db.close()


def test_base_exception_rolls_back_transaction(tmp_path):
    db = LocalCalendarDB(tmp_path / "rollback.db")
    try:
        with pytest.raises(KeyboardInterrupt):
            with db.transaction() as conn:
                conn.execute(
                    "INSERT INTO calendars (tenant_id, owner_user_id, name, timezone, visibility, created_at, updated_at) "
                    "VALUES ('local', 1, 'Aborted', 'UTC', 'private', '2026-12-08T00:00:00+00:00', '2026-12-08T00:00:00+00:00')"
                )
                raise KeyboardInterrupt()
        assert db.list_calendars() == []
    finally:
        db.close()


def test_recovery_adapter_validates_live_calendar_db(tmp_path):
    db_path = tmp_path / "tldw_chatbook_calendar.db"
    db = LocalCalendarDB(db_path)
    db.create_calendar(name="Personal", timezone="UTC")
    db.close()

    adapters = recovery_adapters()
    assert len(adapters) == 1
    assert adapters[0].owner_id == "calendar.local"
    assert adapters[0].validate(db_path) == ()


def test_missing_calendar_raises_not_found(tmp_path):
    db = LocalCalendarDB(tmp_path / "missing.db")
    try:
        with pytest.raises(CalendarNotFound):
            db.get_calendar(9999)
    finally:
        db.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/Calendar/test_local_calendar_db.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.Calendar_Interop.local_calendar_db'`

- [ ] **Step 3: Implement `LocalCalendarDB`, `Calendar_Interop/recovery.py`, and wire `private_sqlite.py` & `Backup_Recovery`**

Create `tldw_chatbook/Calendar_Interop/local_calendar_db.py` inheriting `SQLiteStoreKernel` directly:
- `@declare_store("calendar.local")`, `_kernel_sqlite_owner = "calendar.local"`.
- In `__init__(self, db_path: str | Path)`: set `self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path`, `self.db_path_str = str(db_path)`, `self.is_memory_db = str(db_path) == ":memory:"`, call `self._init_store_kernel()`, `self._join_connection_registry(db_path)`, and initialize schema inside `self.transaction()`.
- `_configure_connection(self, conn)`: sets `conn.row_factory = sqlite3.Row`, `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL` (unless `self.is_memory_db`), `PRAGMA synchronous = NORMAL`, `conn.isolation_level = None`.
- Exact DDL tables: `local_calendar_schema_meta`, `calendars`, `calendar_memberships`, `calendar_items` (`external_binding_id INTEGER` with no dangling FK, `ux_calendar_items_external_source`), `calendar_recurrences`, `calendar_annotations`, `calendar_links`.
- Implement all typed row dataclasses and CRUD/overlay/link/window-query methods using parameterized queries exclusively.
- Create `tldw_chatbook/Calendar_Interop/recovery.py` mirroring `Kanban_Interop/recovery.py` with exact captured v1 DDL tuple `_SCHEMA`, `_CalendarAdapter(_SQLiteDeclaration)` using `"recovery.operations.calendar"` and `SELECT CAST(value AS INTEGER) FROM local_calendar_schema_meta WHERE key='schema_version'`, returning `optional_default=True`.
- Add `"calendar.local"` (`_PRIVATE_OR_MEMORY`) and `"recovery.operations.calendar"` (`_READ_ONLY_URI` / backup copy policy matching `recovery.operations.kanban`) to `tldw_chatbook/DB/private_sqlite.py`.
- Register `"calendar.local"` in `Backup_Recovery/inventory.py`, `Backup_Recovery/data_groups.py`, `Backup_Recovery/sqlite_validation.py`, and update the governance test inventories (`test_private_sqlite.py`, `test_private_sqlite_inventory.py`, `test_private_sqlite_interop_owners.py`, `test_operational_owners.py`, `test_lazy_default_owner_discovery.py`, `test_participants_public_names.py`).

- [ ] **Step 4: Run DB and backup governance tests**

Run:
```bash
pytest Tests/Calendar/test_local_calendar_db.py Tests/DB/test_private_sqlite.py Tests/DB/test_private_sqlite_inventory.py Tests/DB/test_private_sqlite_interop_owners.py Tests/Backup_Recovery/test_operational_owners.py Tests/Backup_Recovery/test_lazy_default_owner_discovery.py Tests/Architecture/test_participants_public_names.py -v
```
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/local_calendar_db.py tldw_chatbook/Calendar_Interop/recovery.py tldw_chatbook/DB/private_sqlite.py tldw_chatbook/Backup_Recovery/ Tests/Calendar/test_local_calendar_db.py Tests/DB/ Tests/Backup_Recovery/ Tests/Architecture/test_participants_public_names.py
git commit -m "feat(calendar): add LocalCalendarDB store and Backup_Recovery registration"
```

---

### Task 3: Pure-Stdlib Recurrence & Agenda/Week View Expansion Engine

**Files:**
- Create: `tldw_chatbook/Calendar_Interop/recurrence.py`
- Create: `tldw_chatbook/Calendar_Interop/view_service.py`
- Test: `Tests/Calendar/test_calendar_recurrence_and_views.py`

**Interfaces:**
- Consumes: `Calendar_Interop.constants`, `Calendar_Interop.errors`, `Calendar_Interop.local_calendar_db` row types
- Produces:
  - `Calendar_Interop.recurrence`:
    - `LocalRecurrenceRule` (`freq`, `interval`, `count`, `until`, `wkst`, `byday`, `complex_clauses`, `from_rrule(rrule: str) -> LocalRecurrenceRule`)
    - `RecurrenceOccurrence(occurrence_index: int, start_at: date | datetime, end_at: date | datetime | None)`
    - `RecurrenceExpansionResult(occurrences: list[RecurrenceOccurrence], partial: bool, warnings: list[str])`
    - `validate_query_window(start_at, end_at) -> tuple[datetime, datetime]`
    - `expand_recurrence_set(item_start, item_end, all_day, timezone_name, rrule, rdate, exdate, window_start, window_end, max_occurrences=MAX_EXPANDED_OCCURRENCES) -> RecurrenceExpansionResult`
  - `Calendar_Interop.view_service`:
    - `CalendarViewFilters(calendar_ids=None, include_scheduled_tasks=True, include_provider_tombstones=False)`
    - `CalendarViewService(db: LocalCalendarDB, scheduled_tasks_loader: Callable[..., Awaitable[tuple[list[CalendarViewItemResponse], list[str]]]] | None = None)`
    - `async def agenda(start_at, end_at, filters=None) -> CalendarViewResponse`
    - `async def week(week_start, timezone="UTC", filters=None) -> CalendarViewResponse`

- [ ] **Step 1: Write failing recurrence & view expansion tests**

Create `Tests/Calendar/test_calendar_recurrence_and_views.py`:

```python
"""Tests for pure-stdlib recurrence rules, Agenda/Week expansion, and temporal fidelity."""

from __future__ import annotations

import pytest

from tldw_chatbook.Calendar_Interop.errors import CalendarValidationError
from tldw_chatbook.Calendar_Interop.local_calendar_db import LocalCalendarDB
from tldw_chatbook.Calendar_Interop.recurrence import (
    LocalRecurrenceRule,
    expand_recurrence_set,
    validate_query_window,
)
from tldw_chatbook.Calendar_Interop.view_service import CalendarViewService


def test_query_window_rejects_over_370_days():
    with pytest.raises(CalendarValidationError):
        validate_query_window("2026-01-01T00:00:00Z", "2027-02-01T00:00:00Z")


def test_weekly_byday_with_rdate_and_exdate():
    res = expand_recurrence_set(
        item_start="2026-12-01T09:00:00-08:00",
        item_end="2026-12-01T10:00:00-08:00",
        all_day=False,
        timezone_name="America/Los_Angeles",
        rrule="FREQ=WEEKLY;BYDAY=TU,TH;COUNT=6",
        rdate=["2026-12-09T09:00:00-08:00"],
        exdate=["2026-12-03T09:00:00-08:00"],
        window_start="2026-12-01T00:00:00-08:00",
        window_end="2026-12-20T00:00:00-08:00",
    )
    assert res.partial is False
    starts = [o.start_at.isoformat() for o in res.occurrences]
    assert "2026-12-03T09:00:00-08:00" not in starts
    assert "2026-12-09T09:00:00-08:00" in starts
    assert len(starts) == 6  # 6 from rule - 1 exdate + 1 rdate


def test_high_frequency_rule_seeks_to_window_and_caps_at_2000():
    res = expand_recurrence_set(
        item_start="2020-01-01T09:00:00+00:00",
        item_end="2020-01-01T09:30:00+00:00",
        all_day=False,
        timezone_name="UTC",
        rrule="FREQ=DAILY",
        rdate=None,
        exdate=None,
        window_start="2026-12-01T00:00:00+00:00",
        window_end="2026-12-10T00:00:00+00:00",
        max_occurrences=5,
    )
    assert res.partial is True
    assert len(res.occurrences) == 5
    assert any("limit" in w.lower() or "cap" in w.lower() for w in res.warnings)


def test_complex_byxxx_preserves_rule_with_partial_warning():
    rule = LocalRecurrenceRule.from_rrule("FREQ=MONTHLY;BYDAY=2MO;BYSETPOS=1", strict=False)
    assert rule.complex_clauses
    res = expand_recurrence_set(
        item_start="2026-12-01T09:00:00+00:00",
        item_end=None,
        all_day=False,
        timezone_name="UTC",
        rrule="FREQ=MONTHLY;BYDAY=2MO;BYSETPOS=1",
        rdate=None,
        exdate=None,
        window_start="2026-12-01T00:00:00+00:00",
        window_end="2026-12-31T00:00:00+00:00",
    )
    assert res.partial is True
    assert res.warnings


@pytest.mark.asyncio
async def test_week_view_preserves_all_day_civil_dates_and_merges_tag_overlays(tmp_path):
    db = LocalCalendarDB(tmp_path / "views.db")
    try:
        cal = db.create_calendar(name="Personal", timezone="America/Los_Angeles")
        all_day = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Offsite",
            start_at="2026-12-08",
            end_at="2026-12-10",
            all_day=True,
            local_tags=["work"],
        )
        db.set_actor_local_tags(all_day.id, author_user_id=1, tags=["travel", "work"])
        svc = CalendarViewService(db=db)
        week = await svc.week(week_start="2026-12-07", timezone="America/Los_Angeles")
        assert len(week.items) == 1
        assert week.items[0].all_day is True
        assert week.items[0].start_at == "2026-12-08"
        assert week.items[0].local_tags == ["work", "travel"]
    finally:
        db.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/Calendar/test_calendar_recurrence_and_views.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.Calendar_Interop.recurrence'`

- [ ] **Step 3: Implement `recurrence.py` and `view_service.py` using pure Python 3.12 stdlib**

Key implementation details:
- `recurrence.py`: parse ISO timestamps/dates via `datetime.fromisoformat` / `date.fromisoformat` + `zoneinfo.ZoneInfo`; implement `LocalRecurrenceRule.from_rrule(...)` supporting `FREQ=DAILY|WEEKLY|MONTHLY`, `INTERVAL`, `COUNT`, `UNTIL`, `WKST`, plain `BYDAY` (`MO..SU`); detect unsupported `BYxxx` clauses and emit a partial warning; seek directly to `window_start` for unbounded/distant `DTSTART` rules (`DAILY`/`WEEKLY`/`MONTHLY` arithmetic without scanning years of history); apply `RDATE` additions and `EXDATE` exclusions; enforce `MAX_QUERY_WINDOW_DAYS = 370` and `MAX_EXPANDED_OCCURRENCES = 2000`.
- `view_service.py`: batch-load candidate items, recurrences, tag overlays, and links; expand recurring items with occurrence IDs `f"calendar_item:{item.id}:occurrence:{idx}:{start_at}"` and non-recurring items with `f"calendar_item:{item.id}"`; keep civil `YYYY-MM-DD` strings for `all_day=True`; merge `item.local_tags` + actor overlay tags via `_merge_tags`; attach `read_only_reason = "provider"` if `item.provider_owned`; call optional `scheduled_tasks_loader(window_start, window_end)` and merge warnings/items sorted by `(start_at or due_at, id)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest Tests/Calendar/test_calendar_recurrence_and_views.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/recurrence.py tldw_chatbook/Calendar_Interop/view_service.py Tests/Calendar/test_calendar_recurrence_and_views.py
git commit -m "feat(calendar): add pure-stdlib recurrence engine and Agenda/Week view service"
```

---

### Task 4: `LocalCalendarService` with Scheduled Tasks Projections & Reminder Handoff

**Files:**
- Create: `tldw_chatbook/Calendar_Interop/local_calendar_service.py`
- Modify: `Tests/Calendar/test_calendar_recurrence_and_views.py` (append local service, read-only lock, copy, Scheduled Tasks projection, and reminder handoff tests)

**Interfaces:**
- Consumes: `LocalCalendarDB`, `CalendarViewService`, `CalendarRecurrenceRequest` / `CalendarItemCreateRequest` / `CalendarItemUpdateRequest` / `CalendarReminderCreateRequest` schemas, `Scheduling.schedule_compute.compute_next_run_at`, optional `scheduling_service_provider`
- Produces:
  - `LocalCalendarService(db_path: str | Path, *, scheduling_service_provider=None, policy_enforcer=None)` with async methods mirroring `ServerCalendarService`:
    - `ensure_default_calendar(timezone=None) -> CalendarResponse`
    - `create_calendar(payload) -> CalendarResponse`, `list_calendars() -> CalendarListResponse`
    - `create_item(payload) -> CalendarItemResponse`, `update_item(item_id, payload) -> CalendarItemResponse`, `delete_item(item_id) -> CalendarItemDeleteResponse`, `copy_item(item_id, payload=None) -> CalendarItemResponse`
    - `get_agenda(start_at, end_at, calendar_ids=None, include_scheduled_tasks=True) -> CalendarViewResponse`
    - `get_week(week_start, timezone="UTC", calendar_ids=None, include_scheduled_tasks=True) -> CalendarViewResponse`
    - `list_annotations(item_id) -> CalendarAnnotationListResponse`, `create_annotation(item_id, payload) -> CalendarAnnotationResponse`
    - `update_local_tags(item_id, payload) -> CalendarItemResponse`
    - `list_links(item_id) -> CalendarLinkListResponse`, `create_link(item_id, payload) -> CalendarLinkResponse`, `delete_link(item_id, link_id) -> CalendarLinkDeleteResponse`
    - `create_reminder(payload) -> CalendarReminderResponse`
    - `close() -> None`

- [ ] **Step 1: Add failing tests for `LocalCalendarService` (provider read-only lock, copy, projections, reminder handoff)**

Append to `Tests/Calendar/test_calendar_recurrence_and_views.py`:

```python
from types import SimpleNamespace
from datetime import datetime, timezone
from tldw_chatbook.Calendar_Interop.errors import CalendarReadOnlyError
from tldw_chatbook.Calendar_Interop.local_calendar_service import LocalCalendarService
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarItemCopyRequest,
    CalendarItemCreateRequest,
    CalendarItemUpdateRequest,
    CalendarLocalTagsUpdateRequest,
    CalendarReminderCreateRequest,
)


class _StubSchedulingService:
    def __init__(self):
        self.created_reminders = []
        self.db = SimpleNamespace(
            list_automation_definitions=lambda owner_id=None: [
                {
                    "id": "auto-1",
                    "owner_id": "local",
                    "name": "Weekly Digest",
                    "description": "Summarize notes",
                    "lifecycle": "active",
                    "schedule": {"kind": "one_time", "run_at": "2026-12-09T10:00:00+00:00", "timezone": "UTC"},
                }
            ]
        )

    async def list_tasks(self, owner_id="local", *, include_projections=True):
        return [
            SimpleNamespace(
                id="rem-1",
                owner_id="local",
                title="Pay invoice",
                body="Monthly bill",
                enabled=True,
                next_run_at=datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc),
                last_run_at=None,
                timezone="UTC",
                schedule_kind="one_time",
            ),
            SimpleNamespace(
                id="rem-server",
                owner_id="server:7",
                title="Server only",
                body=None,
                enabled=True,
                next_run_at=datetime(2026, 12, 8, 17, 0, tzinfo=timezone.utc),
                last_run_at=None,
                timezone="UTC",
                schedule_kind="one_time",
            ),
        ]

    async def create_reminder(self, payload, *, owner_id=None):
        self.created_reminders.append((owner_id, payload))
        return SimpleNamespace(
            id="rem-new",
            title=payload["title"],
            body=payload.get("body"),
            enabled=True,
            next_run_at=datetime(2026, 12, 8, 16, 45, tzinfo=timezone.utc),
            timezone=payload.get("timezone") or "UTC",
        )


@pytest.mark.asyncio
async def test_local_service_enforces_provider_readonly_and_supports_copy_and_tags(tmp_path):
    svc = LocalCalendarService(db_path=tmp_path / "svc.db")
    try:
        cal = await svc.ensure_default_calendar(timezone="UTC")
        # Simulate a provider-owned record directly in LocalCalendarDB (for future local CalDAV)
        prov = svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="External Standup",
            start_at="2026-12-08T15:00:00+00:00",
            source_owner="provider",
            provider_owned=True,
        )
        with pytest.raises(CalendarReadOnlyError):
            await svc.update_item(prov.id, CalendarItemUpdateRequest(title="Hacked"))
        with pytest.raises(CalendarReadOnlyError):
            await svc.delete_item(prov.id)

        # Tags and copy remain allowed on provider items
        tagged = await svc.update_local_tags(prov.id, CalendarLocalTagsUpdateRequest(tags=["external"]))
        assert "external" in tagged.local_tags
        copied = await svc.copy_item(prov.id, CalendarItemCopyRequest(title="Local Copy"))
        assert copied.source_owner == "tldw" and copied.provider_owned is False
        assert copied.copied_from_item_id == prov.id
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_local_service_projects_scheduled_tasks_and_delegates_reminder_handoff(tmp_path):
    sched = _StubSchedulingService()
    svc = LocalCalendarService(
        db_path=tmp_path / "sched.db", scheduling_service_provider=lambda: sched
    )
    try:
        cal = await svc.ensure_default_calendar(timezone="UTC")
        item = await svc.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Launch",
                start_at="2026-12-08T18:00:00+00:00",
            )
        )
        agenda = await svc.get_agenda("2026-12-08T00:00:00+00:00", "2026-12-10T00:00:00+00:00")
        proj_ids = [i.id for i in agenda.items if i.source_owner == "linked_projection"]
        assert "projection:scheduled_task:rem-1" in proj_ids
        assert "projection:scheduled_task:auto-1" in proj_ids
        assert "projection:scheduled_task:rem-server" not in proj_ids

        res = await svc.create_reminder(
            CalendarReminderCreateRequest(
                calendar_item_id=item.id,
                title="Launch T-15",
                schedule_kind="one_time",
                run_at="2026-12-08T17:45:00+00:00",
            )
        )
        assert res.calendar_item_id == item.id
        assert res.projection.link_id == str(item.id)
        assert sched.created_reminders[0][0] == "local"
        assert sched.created_reminders[0][1]["link_type"] == "calendar_item"
    finally:
        svc.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/Calendar/test_calendar_recurrence_and_views.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.Calendar_Interop.local_calendar_service'`

- [ ] **Step 3: Implement `tldw_chatbook/Calendar_Interop/local_calendar_service.py`**

Implement `LocalCalendarService`:
- Enforces `policy_enforcer` checks (`calendar.*.local`) when supplied.
- Enforces `CalendarReadOnlyError` on `update_item` / `delete_item` whenever `item.provider_owned` or `item.source_owner != "tldw"`.
- On `create_item`, inherits parent calendar's `timezone` when `payload.timezone is None`, validates `payload.recurrence.rrule` via `LocalRecurrenceRule.from_rrule`, and writes item + recurrence atomically.
- On `update_item`, applies only `payload.model_fields_set` (never clobbering unset `recurrence` or timestamps).
- On `copy_item`, clones title/description/location/times/timezone/all_day/status/local_tags/metadata/recurrence into a new `source_owner="tldw"`, `provider_owned=False`, `copied_from_item_id=source.id` item.
- Implements `_load_local_scheduled_projections(window_start, window_end)` reading `scheduling_service.list_tasks(owner_id="local", include_projections=True)` + `scheduling_service.db.list_automation_definitions(owner_id="local")` (filtering out `server:*` and disabled/inactive entries, computing automation `next_run_at` with `compute_next_run_at`), catching any scheduler error as a warning without breaking views.
- Implements `create_reminder` delegating to `scheduling_service.create_reminder(..., owner_id="local")`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest Tests/Calendar/test_calendar_recurrence_and_views.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/local_calendar_service.py Tests/Calendar/test_calendar_recurrence_and_views.py
git commit -m "feat(calendar): add LocalCalendarService with Scheduled Tasks projections and reminder handoff"
```

---

### Task 5: 33-Endpoint `CalendarClientMixin`, `ServerCalendarService`, `runtime_policy` & `CalendarScopeService`

**Files:**
- Create: `tldw_chatbook/tldw_api/calendar_client_mixin.py`
- Modify: `tldw_chatbook/tldw_api/client.py:1122` (`class TLDWAPIClient(CalendarClientMixin):`)
- Modify: `tldw_chatbook/runtime_policy/registry.py` (add `"calendar_core"` and `"calendar_external_sync"` to `FULL_AUDITED_CAPABILITY_IDS` and `AUDITED_CAPABILITY_SEEDS`)
- Modify: `tldw_chatbook/runtime_policy/domain_edge_contracts.py` (add `"calendar"` `DomainEdgeContract`)
- Create: `tldw_chatbook/Calendar_Interop/server_calendar_service.py`
- Create: `tldw_chatbook/Calendar_Interop/calendar_scope_service.py`
- Create: `tldw_chatbook/Calendar_Interop/__init__.py`
- Test: `Tests/Calendar/test_calendar_server_and_scope.py`

**Interfaces:**
- Consumes: `TLDWAPIClient._request`, `Calendar_Interop.errors`, `Calendar_Interop.local_calendar_service.LocalCalendarService`, `runtime_policy` (`PolicyDeniedError`, `build_runtime_api_client_provider_from_config`)
- Produces:
  - 33 async methods on `TLDWAPIClient` via `CalendarClientMixin`:
    - `create_calendar`, `list_calendars`, `add_calendar_membership`, `list_calendar_memberships`, `remove_calendar_membership`
    - `create_calendar_item`, `update_calendar_item`, `delete_calendar_item`, `get_calendar_agenda`, `get_calendar_week`
    - `list_calendar_annotations`, `create_calendar_annotation`, `update_calendar_local_tags`, `create_calendar_link`, `list_calendar_links`, `delete_calendar_link`, `copy_calendar_item`, `create_calendar_reminder`
    - `list_external_calendar_accounts`, `create_external_calendar_account`, `verify_external_calendar_account`, `discover_external_calendars`, `revoke_external_calendar_account`, `delete_external_calendar_account`
    - `create_external_calendar_binding`, `list_external_calendar_bindings`, `update_external_calendar_binding`, `enable_external_calendar_binding`, `disable_external_calendar_binding`, `delete_external_calendar_binding`, `get_external_calendar_binding_sync_status`, `list_external_calendar_binding_sync_events`, `trigger_external_calendar_sync`
  - `ServerCalendarService(client=None, client_provider=None, policy_enforcer=None)` with `from_config(...)`, structured PR #3019 error mapping, and `CALENDAR_OPERATION_SPECS`.
  - `CalendarScopeService(local_service=None, server_service=None, policy_enforcer=None, active_source_provider=None)` with `CalendarBackend.LOCAL` / `CalendarBackend.SERVER`, `invoke(...)`, dynamic operation dispatch, and `get_capabilities(mode=None)`.

- [ ] **Step 1: Write failing tests for all 33 client methods, structured error mapping, `runtime_policy`, and `CalendarScopeService`**

Create `Tests/Calendar/test_calendar_server_and_scope.py`:

```python
"""Tests for TLDWAPIClient calendar mixin, ServerCalendarService, runtime_policy, and CalendarScopeService."""

from __future__ import annotations

import httpx
import pytest

from Tests.Calendar.fixtures.pr3019_responses import (
    CALENDAR_ITEM_RESPONSE,
    CALENDAR_REMINDER_RESPONSE,
    CALENDAR_RESPONSE,
    CALENDAR_VIEW_RESPONSE,
    EXTERNAL_ACCOUNT_RESPONSE,
    EXTERNAL_BINDING_RESPONSE,
    SYNC_EVENT_RESPONSE,
)
from tldw_chatbook.Calendar_Interop import (
    CalendarBackend,
    CalendarScopeService,
    LocalCalendarService,
    ServerCalendarService,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarItemNotFound,
    CalendarPermissionDenied,
    CalendarRateLimitError,
    CalendarReadOnlyError,
    CalendarRouteDisabledError,
)
from tldw_chatbook.runtime_policy.domain_edge_contracts import get_domain_edge_contract
from tldw_chatbook.runtime_policy.registry import FULL_AUDITED_CAPABILITY_IDS
from tldw_chatbook.tldw_api.client import TLDWAPIClient


def _make_client(handler) -> TLDWAPIClient:
    transport = httpx.MockTransport(handler)
    client = TLDWAPIClient(base_url="https://example.test", token="secret-key")
    client._client = httpx.AsyncClient(
        base_url="https://example.test",
        transport=transport,
        headers={"X-API-KEY": "secret-key"},
    )
    return client


@pytest.mark.asyncio
async def test_agenda_passes_repeated_calendar_ids_and_parses_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["params"] = list(request.url.params.multi_items())
        return httpx.Response(200, json=CALENDAR_VIEW_RESPONSE)

    client = _make_client(handler)
    try:
        view = await client.get_calendar_agenda(
            start_at="2026-12-07T00:00:00Z",
            end_at="2026-12-14T00:00:00Z",
            calendar_ids=[1, 2],
            include_scheduled_tasks=True,
        )
        assert seen["path"] == "/api/v1/calendar/views/agenda"
        assert ("calendar_ids", "1") in seen["params"]
        assert ("calendar_ids", "2") in seen["params"]
        assert view.partial is True and len(view.items) == 3
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_server_service_distinguishes_disabled_route_vs_not_found_and_maps_codes():
    async def run_with(status_code: int, payload: dict, op: str, *args):
        client = _make_client(lambda _req: httpx.Response(status_code, json=payload))
        try:
            svc = ServerCalendarService(client=client)
            return await getattr(svc, op)(*args)
        finally:
            await client.close()

    with pytest.raises(CalendarRouteDisabledError):
        await run_with(404, {"detail": "Not Found"}, "list_calendars")

    with pytest.raises(CalendarItemNotFound):
        await run_with(
            404,
            {"detail": {"code": "calendar_not_found", "message": "Calendar item not found: 99"}},
            "delete_item",
            99,
        )

    with pytest.raises(CalendarReadOnlyError):
        await run_with(
            409,
            {"detail": {"code": "item_read_only", "message": "Provider item is read-only"}},
            "delete_item",
            20,
        )

    with pytest.raises(CalendarPermissionDenied):
        await run_with(
            403,
            {"detail": {"code": "calendar_permission_denied", "message": "Forbidden"}},
            "list_calendars",
        )

    with pytest.raises(CalendarRateLimitError):
        await run_with(429, {"detail": "Rate limit exceeded"}, "list_calendars")


@pytest.mark.asyncio
async def test_scope_service_resolves_active_source_and_advertises_local_capabilities(tmp_path):
    assert "calendar_core" in FULL_AUDITED_CAPABILITY_IDS
    assert "calendar_external_sync" in FULL_AUDITED_CAPABILITY_IDS
    assert get_domain_edge_contract("calendar").authority == "local_and_server"

    local = LocalCalendarService(db_path=tmp_path / "scope.db")
    try:
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        cals = await scope.list_calendars()
        assert cals.total == 0
        caps = scope.get_capabilities(mode=CalendarBackend.LOCAL)
        by_id = {c["operation_id"]: c for c in caps}
        assert by_id["calendar.external_sync.local"]["reason_code"] == "server_required"
        assert by_id["calendar.memberships.local"]["reason_code"] == "not_implemented_locally"
    finally:
        local.close()


@pytest.mark.asyncio
async def test_all_external_sync_and_reminder_routes_exist_on_client():
    routes = {
        ("GET", "/api/v1/calendar/calendars"): {"items": [CALENDAR_RESPONSE], "total": 1},
        ("POST", "/api/v1/calendar/calendars"): CALENDAR_RESPONSE,
        ("POST", "/api/v1/calendar/items"): CALENDAR_ITEM_RESPONSE,
        ("POST", "/api/v1/calendar/reminders"): CALENDAR_REMINDER_RESPONSE,
        ("GET", "/api/v1/calendar/external/accounts"): {"items": [EXTERNAL_ACCOUNT_RESPONSE], "total": 1},
        ("POST", "/api/v1/calendar/external/accounts/4/verify"): {"account_id": 4, "verified": True, "status": "active", "error": None},
        ("POST", "/api/v1/calendar/external/accounts/4/discover"): {"items": [{"remote_calendar_id": "r1", "remote_display_name": "Default", "provider_capabilities": {}}]},
        ("GET", "/api/v1/calendar/external/accounts/4/bindings"): {"items": [EXTERNAL_BINDING_RESPONSE], "total": 1},
        ("GET", "/api/v1/calendar/external/bindings/8/sync-status"): EXTERNAL_BINDING_RESPONSE,
        ("GET", "/api/v1/calendar/external/bindings/8/sync-events"): {"items": [SYNC_EVENT_RESPONSE], "total": 1},
        ("POST", "/api/v1/calendar/external/bindings/8/sync"): {"binding_id": 8, "queued": True, "status": "queued", "job_id": 42, "idempotency_key": "k"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        key = (request.method, request.url.path)
        assert key in routes, f"Unexpected route {key}"
        return httpx.Response(200, json=routes[key])

    client = _make_client(handler)
    try:
        assert (await client.list_calendars()).total == 1
        assert (await client.list_external_calendar_accounts()).total == 1
        assert (await client.verify_external_calendar_account(4)).verified is True
        assert len((await client.discover_external_calendars(4)).items) == 1
        assert (await client.list_external_calendar_bindings(4)).total == 1
        assert (await client.get_external_calendar_binding_sync_status(8)).id == 8
        assert (await client.list_external_calendar_binding_sync_events(8)).total == 1
        assert (await client.trigger_external_calendar_sync(8)).queued is True
    finally:
        await client.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/Calendar/test_calendar_server_and_scope.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `CalendarClientMixin`, mix into `TLDWAPIClient`, add `runtime_policy` entries, `ServerCalendarService`, and `CalendarScopeService`**

- In `tldw_chatbook/tldw_api/calendar_client_mixin.py`: use `from __future__ import annotations`, `if TYPE_CHECKING:`, and deferred per-method imports of `tldw_chatbook.tldw_api.calendar_schemas` so `TLDWAPIClient` pays zero extra import cost at boot. Implement all 33 `/api/v1/calendar/*` methods; pass `calendar_ids` as repeated `params` tuples `[("calendar_ids", str(cid)), ...]`.
- In `tldw_chatbook/tldw_api/client.py`: inherit `CalendarClientMixin` on `TLDWAPIClient`.
- In `tldw_chatbook/runtime_policy/registry.py` and `domain_edge_contracts.py`: register `"calendar_core"` (`SEPARATED_SOURCES`), `"calendar_external_sync"` (`REMOTE_ONLY_SOURCES`), and the `"calendar"` `DomainEdgeContract`.
- In `tldw_chatbook/Calendar_Interop/server_calendar_service.py`: map `APIResponseError` / `APIRequestError` structured payloads (`item_read_only` 409, `calendar_not_found` 404, generic `"Not Found"` 404 on root routes → `CalendarRouteDisabledError`, `403` → `CalendarPermissionDenied`, `400`/`422` → `CalendarValidationError`, `429` → `CalendarRateLimitError`) and enforce `runtime_policy` action IDs.
- In `tldw_chatbook/Calendar_Interop/calendar_scope_service.py`: resolve `mode=None` via `active_source_provider` (default `"local"`), route to `local_service` or `server_service`, and return `REQUIRED_UNSUPPORTED_REASON_CODES`-compliant capability reports.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest Tests/Calendar/test_calendar_server_and_scope.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/tldw_api/calendar_client_mixin.py tldw_chatbook/tldw_api/client.py tldw_chatbook/runtime_policy/ tldw_chatbook/Calendar_Interop/ Tests/Calendar/test_calendar_server_and_scope.py
git commit -m "feat(calendar): add 33-endpoint API client mixin, ServerCalendarService, runtime policy, and CalendarScopeService"
```

---

### Task 6: Lazy App Wiring, `f10` Shell Destination, Schedules Deep-Link Hook, CSS Split & Docs Lockstep

**Files:**
- Modify: `tldw_chatbook/Constants.py` (add `TAB_CALENDAR = "calendar"`, `SCHEDULES_NAV_CONTEXT_TASK_ID = "task_id"`)
- Modify: `tldw_chatbook/app.py:1632` (init `_server_calendar_service`, `_local_calendar_service`, `_calendar_scope_service`, `_calendar_services_lock`)
- Modify: `tldw_chatbook/app_service_wiring.py:1050` (add lazy `_build_calendar_services`, `calendar_scope_service`, `server_calendar_service`, `local_calendar_service`)
- Modify: `tldw_chatbook/UI/Navigation/shell_destinations.py:190,227` (add `"calendar"` to `SHELL_DESTINATION_ORDER` and `"calendar": "f10"` to `SHELL_DESTINATION_SHORTCUTS`)
- Modify: `tldw_chatbook/UI/Navigation/screen_registry.py:86,180` (add `TAB_CALENDAR` to `_SCREEN_OWNED_ROUTE_CSS` and `_SCREEN_ROUTES`, `reusable=False`)
- Modify: `tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py` (add lightweight `apply_navigation_context` honoring `SCHEDULES_NAV_CONTEXT_TASK_ID`)
- Create: `tldw_chatbook/css/features/_calendar.tcss` (token-only `$ds-*` rules prefixed with `.calendar-*` / `#calendar-*`)
- Modify: `tldw_chatbook/css/build_css.py` (add `"features/_calendar.tcss"` to `CSS_MODULES` and `ScreenOwnedSplit` for `screen_feature_calendar.tcss`)
- Create: `Docs/User_Guide/calendar.md`
- Modify: `Docs/User_Guide/index.md`, `README.md` (add `F10` Calendar row & update F-key runs)
- Modify: `Tests/App/test_boot_no_feature_db_files.py`, `Tests/UI/test_command_palette_shell_routes.py`, `Tests/UI/css_destination_tour.py`

**Interfaces:**
- Consumes: `Calendar_Interop.{CalendarScopeService, LocalCalendarService, ServerCalendarService}`
- Produces:
  - `Constants.TAB_CALENDAR = "calendar"`, `Constants.SCHEDULES_NAV_CONTEXT_TASK_ID = "task_id"`
  - `TldwCli.calendar_scope_service`, `TldwCli.local_calendar_service`, `TldwCli.server_calendar_service` (lazy properties)
  - Generated `tldw_chatbook/css/screen_feature_calendar.tcss` + rebuilt `tldw_cli_modular.tcss`
  - `SchedulesWorkbench.apply_navigation_context(context: dict[str, Any] | None) -> None`

- [ ] **Step 1: Add lockstep assertions and write failing wiring test**

Update `Tests/App/test_boot_no_feature_db_files.py` to include `"tldw_chatbook_calendar.db"`, `Tests/UI/test_command_palette_shell_routes.py` (`== 16`), and `Tests/UI/css_destination_tour.py` (`"calendar"` body entry), and run the contract tests to confirm failure before changes:

Run: `pytest Tests/Docs/test_user_guide_contract.py Tests/UI/test_command_palette_shell_routes.py Tests/App/test_boot_no_feature_db_files.py -v`
Expected: FAIL (until routes, docs, and lazy wiring are updated)

- [ ] **Step 2: Wire `Constants.py`, `app.py`, `app_service_wiring.py`, `shell_destinations.py`, `screen_registry.py`, and `SchedulesWorkbench.apply_navigation_context`**

- Add `TAB_CALENDAR = "calendar"` and `SCHEDULES_NAV_CONTEXT_TASK_ID = "task_id"` in `Constants.py`.
- Add lazy calendar trio builder in `app_service_wiring.py` mirroring `_build_kanban_services` (passing `db_path=get_user_data_dir() / "tldw_chatbook_calendar.db"`, `scheduling_service_provider=lambda: getattr(self, "scheduling_service", None)`, and `active_source_provider=lambda: self.runtime_source_state.active_source`).
- Add `ShellDestination("calendar", "Calendar", "calendar", ...)` and `"calendar": "f10"` in lockstep in `shell_destinations.py`.
- Register `TAB_CALENDAR` in `screen_registry.py` (`"tldw_chatbook.UI.Calendar.calendar_screen"`, `"CalendarScreen"`, `reusable=False`) and `_SCREEN_OWNED_ROUTE_CSS[TAB_CALENDAR] = ("screen_feature_calendar.tcss",)`.
- Add `apply_navigation_context(self, context)` to `SchedulesWorkbench` storing `_pending_focus_task_id = context.get(SCHEDULES_NAV_CONTEXT_TASK_ID)` and selecting that row after queue refresh if present.

- [ ] **Step 3: Create `features/_calendar.tcss`, register `ScreenOwnedSplit` in `build_css.py`, rebuild CSS, and update User Guide & README**

Create `tldw_chatbook/css/features/_calendar.tcss` using **only** `$ds-*` tokens (no raw hex, no un-tokenized literals):
- `#calendar-root`, `#calendar-header`, `#calendar-body`, `#calendar-filter-rail` (`$ds-sidebar-width`, collapses to `display: none` via `.calendar-pane-hidden`), `#calendar-main-pane`, `#calendar-inspector` (`$ds-surface-panel`, `$ds-column-line`), `.calendar-week-strip`, `.calendar-week-column` (`min-width: 22`, `$ds-surface-panel`, `$ds-grid-line`), `.calendar-badge-local`, `.calendar-badge-provider`, `.calendar-badge-scheduled`, `.calendar-readonly-field` (`$ds-disabled-bg`, `$ds-text-disabled-readable`), `.calendar-warning-banner` (`$ds-status-warning`).
- Register `"features/_calendar.tcss"` in `CSS_MODULES` and add `ScreenOwnedSplit(modules=("features/_calendar.tcss",), sheets={"calendar": "screen_feature_calendar.tcss"}, prefixes={"calendar": ("calendar",)}, pinned=frozenset())` in `build_css.py`.
- Run: `python3 tldw_chatbook/css/build_css.py`
- Create `Docs/User_Guide/calendar.md` and add `F10` Calendar to `Docs/User_Guide/index.md` and `README.md`.

- [ ] **Step 4: Run CSS, boot-no-db, user-guide, and shell-route contract tests**

Run:
```bash
pytest Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py Tests/Docs/test_user_guide_contract.py Tests/App/test_boot_no_feature_db_files.py Tests/UI/test_command_palette_shell_routes.py -v
```
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Constants.py tldw_chatbook/app.py tldw_chatbook/app_service_wiring.py tldw_chatbook/UI/Navigation/ tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py tldw_chatbook/css/ Docs/User_Guide/ README.md Tests/App/test_boot_no_feature_db_files.py Tests/UI/test_command_palette_shell_routes.py Tests/UI/css_destination_tour.py
git commit -m "feat(calendar): wire f10 shell destination, lazy app services, CSS split, and User Guide"
```

---

### Task 7: Pure Calendar View Models & Presentational Widgets (`UI/Calendar/`)

**Files:**
- Create: `tldw_chatbook/UI/Calendar/calendar_models.py`
- Create: `tldw_chatbook/UI/Calendar/calendar_widgets.py`
- Test: `Tests/UI/test_calendar_models.py`

**Interfaces:**
- Consumes: `tldw_api.calendar_schemas` (`CalendarResponse`, `CalendarViewItemResponse`, `CalendarViewResponse`, `CalendarAnnotationResponse`, `CalendarLinkResponse`)
- Produces:
  - `calendar_models.py`:
    - `CalendarViewMode = Literal["agenda", "week", "sync"]`
    - `CalendarFilterState(calendar_ids, show_local=True, show_provider=True, show_scheduled=True, show_events=True, show_todos=True, query="")`
    - `CalendarSnapshot(source_mode, view_mode, window_start, window_end, timezone, calendars, items, partial, warnings, capabilities, route_disabled=False, error_message=None)`
    - `filter_calendar_items(items, filters) -> list[CalendarViewItemResponse]`
    - `group_items_by_day(items, tz_name) -> list[tuple[date, list[CalendarViewItemResponse]]]`
    - `build_week_buckets(week_start: date, items, tz_name) -> list[tuple[date, list[CalendarViewItemResponse]]]`
    - `resolve_internal_link_target(item, selected_link=None) -> tuple[str, dict[str, Any]] | None` (whitelisted to `scheduled_task`, `note`, `media`, `conversation` ONLY — rejects arbitrary external URL schemes)
    - `is_item_editable(item) -> bool`, `is_occurrence_edit_locked(item) -> bool`
  - `calendar_widgets.py`:
    - `CalendarOwnershipBadge(Static)` (`markup=False`)
    - `CalendarFilterRail(Vertical)` (calendar toggles, source/kind checkboxes, search `Input`, `+ New Calendar` button)
    - `CalendarAgendaView(VerticalScroll)` (date-grouped selectable rows, `markup=False`)
    - `CalendarWeekView(HorizontalScroll)` (7 day columns with `min-width: 22`, `h`/`l` active day column + `j`/`k` item selection, `markup=False`)
    - `CalendarItemInspector(VerticalScroll)` (read-only/editable metadata summary, tags, annotations, links, action buttons matching ownership rules, `markup=False`)

- [ ] **Step 1: Write failing unit tests for pure view-model logic & safe link resolution**

Create `Tests/UI/test_calendar_models.py`:

```python
"""Unit tests for pure Calendar view-models, filtering, week bucketing, and safe deep-links."""

from __future__ import annotations

from datetime import date

from Tests.Calendar.fixtures.pr3019_responses import CALENDAR_VIEW_RESPONSE
from tldw_chatbook.Constants import (
    LIBRARY_NAV_CONTEXT_MODE,
    LIBRARY_NAV_CONTEXT_NOTE_ID,
    SCHEDULES_NAV_CONTEXT_TASK_ID,
    TAB_LIBRARY,
    TAB_SCHEDULES,
)
from tldw_chatbook.UI.Calendar.calendar_models import (
    CalendarFilterState,
    build_week_buckets,
    filter_calendar_items,
    is_item_editable,
    is_occurrence_edit_locked,
    resolve_internal_link_target,
)
from tldw_chatbook.tldw_api.calendar_schemas import CalendarLinkResponse, CalendarViewResponse


def test_filter_and_ownership_predicates():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    local_item, provider_item, scheduled_item = view.items

    assert is_item_editable(local_item) is True
    assert is_occurrence_edit_locked(local_item) is True  # occurrence_index == 0
    assert is_item_editable(provider_item) is False
    assert is_item_editable(scheduled_item) is False

    only_provider = filter_calendar_items(
        view.items, CalendarFilterState(show_local=False, show_provider=True, show_scheduled=False)
    )
    assert [i.id for i in only_provider] == [provider_item.id]

    by_query = filter_calendar_items(view.items, CalendarFilterState(query="dentist"))
    assert [i.id for i in by_query] == [provider_item.id]


def test_week_bucketing_produces_seven_ordered_days():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    buckets = build_week_buckets(date(2026, 12, 7), view.items, "UTC")
    assert len(buckets) == 7
    assert buckets[0][0] == date(2026, 12, 7)
    assert buckets[6][0] == date(2026, 12, 13)
    tue_ids = [i.id for i in buckets[1][1]]
    assert "calendar_item:10:occurrence:0:2026-12-08T17:00:00+00:00" in tue_ids


def test_internal_link_resolution_whitelists_safe_targets_only():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    local_item, _, scheduled_item = view.items

    assert resolve_internal_link_target(scheduled_item) == (
        TAB_SCHEDULES,
        {SCHEDULES_NAV_CONTEXT_TASK_ID: "rem-1"},
    )
    assert resolve_internal_link_target(local_item, local_item.links[0]) == (
        TAB_LIBRARY,
        {LIBRARY_NAV_CONTEXT_MODE: "notes", LIBRARY_NAV_CONTEXT_NOTE_ID: "note-42"},
    )
    unsafe = CalendarLinkResponse(
        id=9,
        calendar_item_id=10,
        target_type="external_url",
        target_id="javascript:alert(1)",
        label="Bad",
        url="javascript:alert(1)",
        metadata={},
        created_at="2026-12-01T00:00:00Z",
        updated_at="2026-12-01T00:00:00Z",
    )
    assert resolve_internal_link_target(local_item, unsafe) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/UI/test_calendar_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.UI.Calendar'`

- [ ] **Step 3: Implement `calendar_models.py` and `calendar_widgets.py`**

Implement `calendar_models.py` (pure functions, zero Textual dependency) and `calendar_widgets.py` (all text widgets pass `markup=False`, compose canonical `form-*` / `ds-panel` / `sidebar` / `button-group` classes, and emit typed Textual messages for selection, filter changes, and action button clicks).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest Tests/UI/test_calendar_models.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/UI/Calendar/calendar_models.py tldw_chatbook/UI/Calendar/calendar_widgets.py Tests/UI/test_calendar_models.py
git commit -m "feat(calendar): add pure Calendar view models and Textual widgets"
```

---

### Task 8: Safe Modals (`SafeModalDismissMixin`) & Server CalDAV Sync View

**Files:**
- Create: `tldw_chatbook/UI/Calendar/calendar_modals.py`
- Create: `tldw_chatbook/UI/Calendar/calendar_sync_view.py`
- Test: `Tests/UI/test_calendar_modals_and_sync.py`

**Interfaces:**
- Consumes: `SafeModalDismissMixin` (`tldw_chatbook.Widgets.modal_dismissal`), `confirm_quit_discarding_edits` (`tldw_chatbook.Widgets.confirmation_dialog`), `tldw_api.calendar_schemas`, `UI.Calendar.calendar_models`
- Produces:
  - `calendar_modals.py`:
    - `CalendarCreateModal(SafeModalDismissMixin, ModalScreen[CalendarCreateRequest | None])`
    - `CalendarItemModal(SafeModalDismissMixin, ModalScreen[CalendarItemCreateRequest | CalendarItemUpdateRequest | None])` — supports create mode, normal edit mode (sparse patch, preserves unset `recurrence`), and occurrence edit mode (`occurrence_locked=True` disables `kind`/`start_at`/`end_at`/`due_at`/`all_day` with `.calendar-readonly-field` and sends text/context fields only)
    - `CalendarTagsModal(SafeModalDismissMixin, ModalScreen[list[str] | None])`
    - `CalendarAnnotationModal(SafeModalDismissMixin, ModalScreen[CalendarAnnotationCreateRequest | None])`
    - `CalendarLinksModal(SafeModalDismissMixin, ModalScreen[dict[str, Any] | None])` (add/remove links)
    - `CalendarReminderModal(SafeModalDismissMixin, ModalScreen[CalendarReminderCreateRequest | None])`
    - `CalDavAccountModal(SafeModalDismissMixin, ModalScreen[ExternalCalendarAccountCreateRequest | None])` — `Input(password=True)` for password/token, rejects non-`https://` `server_url` locally, warns on non-HTTPS non-loopback `tldw_server` base URL, clears credential inputs on dismiss
    - `CalDavBindingModal(SafeModalDismissMixin, ModalScreen[ExternalCalendarBindingCreateRequest | None])`
  - `calendar_sync_view.py`:
    - `CalendarSyncView(VerticalScroll)` — renders local-mode capability notice when `mode == "local"`, and full CalDAV account list + verify/discover/revoke/delete + bindings + enable/disable/manual-sync + sync-events log when `mode == "server"` (`markup=False` everywhere)

- [ ] **Step 1: Write failing Textual Pilot tests for modals (occurrence edit lock, HTTPS check, Escape/Ctrl+S) and Sync view**

Create `Tests/UI/test_calendar_modals_and_sync.py`:

```python
"""Pilot tests for Calendar safe modals and CalDAV Sync view."""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Input, Static

from Tests.Calendar.fixtures.pr3019_responses import CALENDAR_RESPONSE, CALENDAR_VIEW_RESPONSE
from tldw_chatbook.UI.Calendar.calendar_modals import (
    CalDavAccountModal,
    CalendarItemModal,
)
from tldw_chatbook.UI.Calendar.calendar_sync_view import CalendarSyncView
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarItemUpdateRequest,
    CalendarResponse,
    CalendarViewResponse,
)


class _ModalHostApp(App):
    def compose(self) -> ComposeResult:
        yield Static("host")


@pytest.mark.asyncio
async def test_occurrence_edit_modal_locks_time_and_kind_and_saves_sparse_text_via_ctrl_s():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    occurrence = view.items[0]  # occurrence_index == 0
    results = []

    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = CalendarItemModal(calendars=[cal], editing_item=occurrence)
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        assert modal.query_one("#calendar-item-start", Input).disabled is True
        title_input = modal.query_one("#calendar-item-title", Input)
        title_input.value = "Updated Series Title"
        title_input.focus()
        await pilot.press("ctrl+s")
        await pilot.pause()

    assert len(results) == 1
    patch = results[0]
    assert isinstance(patch, CalendarItemUpdateRequest)
    dumped = patch.model_dump(exclude_unset=True)
    assert dumped["title"] == "Updated Series Title"
    assert "start_at" not in dumped
    assert "kind" not in dumped
    assert "recurrence" not in dumped


@pytest.mark.asyncio
async def test_caldav_account_modal_rejects_http_server_url_locally_and_masks_secret():
    results = []
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = CalDavAccountModal(server_base_url="https://tldw.example.com")
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        pw = modal.query_one("#calendar-caldav-password", Input)
        assert pw.password is True
        modal.query_one("#calendar-caldav-name", Input).value = "Fastmail"
        modal.query_one("#calendar-caldav-url", Input).value = "http://insecure.example.com/dav/"
        pw.value = "app-pass"
        await pilot.press("ctrl+s")
        await pilot.pause()
        # Refused locally — modal remains open
        assert results == []
        await pilot.press("escape")
        await pilot.pause()

    assert results == [None]


@pytest.mark.asyncio
async def test_sync_view_renders_local_capability_notice():
    class _SyncApp(App):
        def compose(self) -> ComposeResult:
            yield CalendarSyncView(id="sync")

    app = _SyncApp()
    async with app.run_test() as pilot:
        view = app.query_one("#sync", CalendarSyncView)
        view.update_state(source_mode="local", accounts=[], bindings=[], sync_events=[])
        await pilot.pause()
        notice = view.query_one("#calendar-sync-local-notice", Static)
        assert "server" in str(notice.render()).lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/UI/test_calendar_modals_and_sync.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.UI.Calendar.calendar_modals'`

- [ ] **Step 3: Implement `calendar_modals.py` and `calendar_sync_view.py`**

Implement all modals inheriting `(SafeModalDismissMixin, ModalScreen[...])` with:
- Escape and backdrop safe cancel (`None` result).
- `ctrl+s` bound for Save inside form inputs (using `check_action` / focused editor state), validating before dismiss, keeping focus in place on validation errors.
- `confirm_quit` wired via `confirm_quit_discarding_edits` whenever form values differ from initial values.
- `CalDavAccountModal` enforces `server_url.startswith("https://")`, masks password/token with `password=True`, and clears credential input values in `_clear_sensitive_fields()` before dismissing.
- `CalendarSyncView` displays server CalDAV accounts/bindings/sync-events with action buttons (`+ Add Account`, `Verify`, `Discover`, `Bind`, `Sync Now`, `Enable/Disable`, `Revoke`, `Delete`) in server mode and the clear capability callout in local mode.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest Tests/UI/test_calendar_modals_and_sync.py Tests/Architecture/test_quit_flow_prompt_choke_point.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/UI/Calendar/calendar_modals.py tldw_chatbook/UI/Calendar/calendar_sync_view.py Tests/UI/test_calendar_modals_and_sync.py
git commit -m "feat(calendar): add SafeModalDismissMixin modals and CalDAV Sync view"
```

---

### Task 9: `CalendarScreen` Workbench Assembly, Pilot E2E Tests & Governance Sweep

**Files:**
- Create: `tldw_chatbook/UI/Calendar/calendar_screen.py`
- Create: `tldw_chatbook/UI/Calendar/__init__.py`
- Test: `Tests/UI/test_calendar_screen.py`

**Interfaces:**
- Consumes: `BaseAppScreen`, `CalendarScopeService`, `calendar_models`, `calendar_widgets`, `calendar_modals`, `calendar_sync_view`, `ConfirmationDialog`
- Produces:
  - `CalendarScreen(BaseAppScreen)` with injectable `scope_service` / `snapshot_loader` for hermetic testing, ADR-299 non-colliding single-letter bindings (`j/k`, `h/l`, `[/]`, `g`, `1/2/3`, `f`, `i`, `/`, `r`, `s`, `n`, `c`, `e`, `d`, `y`, `a`, `t`, `u`, `m`, `o`), `check_action` truthful footer gating, responsive 80×24 sidebar auto-collapse, global `RuntimeIdentity` flip reset, and action-driven exclusive `@work` workers (zero repeating timers).

- [ ] **Step 1: Write failing Pilot E2E tests for `CalendarScreen`**

Create `Tests/UI/test_calendar_screen.py`:

```python
"""Textual Pilot tests for CalendarScreen (views, ownership, keybindings, 80x24, deep-links)."""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult

from tldw_chatbook.Calendar_Interop import CalendarScopeService, LocalCalendarService
from tldw_chatbook.Constants import TAB_SCHEDULES
from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
from tldw_chatbook.tldw_api.calendar_schemas import CalendarItemCreateRequest


class _CalendarTestApp(App):
    def __init__(self, scope_service: CalendarScopeService) -> None:
        super().__init__()
        self.calendar_scope_service = scope_service
        self.navigated: list[tuple[str, dict | None]] = []

    def navigate_to_tab(self, tab_id: str, context: dict | None = None, **_kwargs):
        self.navigated.append((tab_id, context))

    def on_mount(self) -> None:
        self.push_screen(CalendarScreen(scope_service=self.calendar_scope_service))


@pytest.mark.asyncio
async def test_calendar_screen_loads_agenda_week_sync_and_enforces_provider_readonly(tmp_path):
    local = LocalCalendarService(db_path=tmp_path / "ui.db")
    try:
        cal = await local.ensure_default_calendar(timezone="UTC")
        await local.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Local Kickoff",
                start_at="2026-12-08T16:00:00+00:00",
            )
        )
        local.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Provider Standup",
            start_at="2026-12-08T17:00:00+00:00",
            source_owner="provider",
            provider_owned=True,
        )
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarTestApp(scope)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            assert screen.view_mode == "agenda"
            # Switch to Week (2) and Sync (3) and back to Agenda (1)
            await pilot.press("2")
            await pilot.pause()
            assert screen.view_mode == "week"
            await pilot.press("3")
            await pilot.pause()
            assert screen.view_mode == "sync"
            await pilot.press("1")
            await pilot.pause()
            assert screen.view_mode == "agenda"

            # ADR-299 truthful check_action: no server configured => source switch hidden/disabled
            assert screen.check_action("switch_source", ()) is False
            # Moving selection to provider item disables edit/delete but keeps copy/tags active
            screen.select_item_by_title("Provider Standup")
            await pilot.pause()
            assert screen.check_action("edit_item", ()) is False
            assert screen.check_action("delete_item", ()) is False
            assert screen.check_action("copy_item", ()) is True
            assert screen.check_action("edit_tags", ()) is True
    finally:
        local.close()


@pytest.mark.asyncio
async def test_calendar_screen_narrow_80x24_collapses_filter_rail_and_dispatches_deep_link(tmp_path):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from tldw_chatbook.Constants import SCHEDULES_NAV_CONTEXT_TASK_ID

    class _OneTaskScheduler:
        db = SimpleNamespace(list_automation_definitions=lambda owner_id=None: [])

        async def list_tasks(self, owner_id="local", *, include_projections=True):
            return [
                SimpleNamespace(
                    id="rem-1",
                    owner_id="local",
                    title="Morning Check",
                    body=None,
                    enabled=True,
                    next_run_at=datetime.now(timezone.utc),
                    last_run_at=None,
                    timezone="UTC",
                    schedule_kind="one_time",
                )
            ]

    local = LocalCalendarService(
        db_path=tmp_path / "narrow.db",
        scheduling_service_provider=lambda: _OneTaskScheduler(),
    )
    try:
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarTestApp(scope)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, CalendarScreen)
            assert screen.filter_rail_open is False
            # Toggle inspector cleanly with 'i'
            await pilot.press("i")
            await pilot.pause()
            assert screen.inspector_open is False
            # Deep-link from projected scheduled task to TAB_SCHEDULES
            screen.select_item_by_title("Morning Check")
            await pilot.press("o")
            await pilot.pause()
            assert app.navigated == [(TAB_SCHEDULES, {SCHEDULES_NAV_CONTEXT_TASK_ID: "rem-1"})]
    finally:
        local.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/UI/test_calendar_screen.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.UI.Calendar.calendar_screen'`

- [ ] **Step 3: Implement `CalendarScreen` and `UI/Calendar/__init__.py`**

Implement `tldw_chatbook/UI/Calendar/calendar_screen.py`:
- Subclass `BaseAppScreen`; define clean `BINDINGS` with zero collisions (never binding `ctrl+c/v/x/s/d/z/a/r/w/p/q` or `f1`/`f6`; `u` for links, `h`/`l` for week columns, `i` for inspector, `f` for filter rail).
- Implement `check_action(self, action, parameters)` so context-gated actions (`edit_item`, `delete_item`, `copy_item`, `add_annotation`, `edit_tags`, `manage_links`, `create_reminder`, `open_linked`, `switch_source`, `prev_day_column`, `next_day_column`) are active and advertised in the footer **only** when applicable.
- On mount / resize (`on_resize`): auto-collapse `filter_rail_open = False` when `self.size.width < 110`.
- All data loads run in `@work(exclusive=True, group="calendar-refresh")` and mutations in named async workers; refresh after every successful mutation.
- Handle `CalendarRouteDisabledError` by rendering an explicit recovery callout ("Enable `calendar` in `[API-Routes] enable` or switch to Local mode") instead of an opaque error.
- Re-key / reset view state on global `RuntimeIdentity` source flips.
- Export `CalendarScreen` from `tldw_chatbook/UI/Calendar/__init__.py`.

- [ ] **Step 4: Run Calendar Pilot tests + full targeted governance sweep**

Run:
```bash
pytest Tests/Calendar/ Tests/UI/test_calendar_models.py Tests/UI/test_calendar_modals_and_sync.py Tests/UI/test_calendar_screen.py Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py Tests/UI/test_non_obscuring_focus_contract.py Tests/UI/test_command_palette_shell_routes.py Tests/UI/css_destination_tour.py Tests/Docs/test_user_guide_contract.py Tests/App/test_boot_no_feature_db_files.py Tests/DB/test_private_sqlite.py Tests/DB/test_private_sqlite_interop_owners.py Tests/DB/test_feature_store_lazy_open.py Tests/Backup_Recovery/test_operational_owners.py Tests/Backup_Recovery/test_lazy_default_owner_discovery.py Tests/Architecture/test_participants_public_names.py Tests/Architecture/test_quit_flow_prompt_choke_point.py -v
```
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/UI/Calendar/calendar_screen.py tldw_chatbook/UI/Calendar/__init__.py Tests/UI/test_calendar_screen.py
git commit -m "feat(calendar): assemble CalendarScreen workbench and pass governance verification"
```
