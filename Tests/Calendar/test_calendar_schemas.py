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
