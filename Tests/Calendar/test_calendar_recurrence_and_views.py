"""Tests for pure-stdlib recurrence rules, Agenda/Week expansion, and temporal fidelity."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from tldw_chatbook.Calendar_Interop.constants import MAX_QUERY_WINDOW_DAYS
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarError,
    CalendarItemNotFound,
    CalendarReadOnlyError,
    CalendarValidationError,
)
from tldw_chatbook.Calendar_Interop.local_calendar_db import LocalCalendarDB
from tldw_chatbook.Calendar_Interop.local_calendar_service import LocalCalendarService
from tldw_chatbook.Calendar_Interop.recurrence import (
    LocalRecurrenceRule,
    expand_recurrence_set,
    validate_query_window,
)
from tldw_chatbook.Calendar_Interop.view_service import (
    CalendarViewFilters,
    CalendarViewService,
)
from tldw_chatbook.runtime_policy.types import PolicyDecision, PolicyDeniedError
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationCreateRequest,
    CalendarItemCopyRequest,
    CalendarItemCreateRequest,
    CalendarItemUpdateRequest,
    CalendarLinkCreateRequest,
    CalendarLocalTagsUpdateRequest,
    CalendarRecurrenceRequest,
    CalendarReminderCreateRequest,
    CalendarViewItemResponse,
    CalendarViewLinkResponse,
)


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
    # 2020-01-01 -> 2026-12-01 is 2526 days (including leap years 2020 and 2024)
    assert res.occurrences[0].occurrence_index == 2526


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
    # Complex rule avoids unsafe extrapolated instances while preserving the anchor occurrence
    assert [o.start_at.isoformat() for o in res.occurrences] == ["2026-12-01T09:00:00+00:00"]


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
        assert week.items[0].end_at == "2026-12-10"
        assert week.items[0].local_tags == ["work", "travel"]
    finally:
        db.close()


def test_query_window_boundary_and_invalid_bounds():
    start, end = validate_query_window(
        "2026-01-01T00:00:00Z",
        (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=MAX_QUERY_WINDOW_DAYS)).isoformat(),
    )
    assert end - start == timedelta(days=MAX_QUERY_WINDOW_DAYS)

    with pytest.raises(CalendarValidationError):
        validate_query_window("2026-12-10T00:00:00Z", "2026-12-01T00:00:00Z")
    with pytest.raises(CalendarValidationError):
        validate_query_window("2026-12-01T00:00:00Z", "2026-12-01T00:00:00Z")
    with pytest.raises(CalendarValidationError):
        validate_query_window("not-a-date", "2026-12-02T00:00:00Z")


@pytest.mark.parametrize(
    "bad_tz",
    ["Invalid/Timezone", "", "/etc/passwd", "../UTC", "UTC\x00"],
)
def test_invalid_timezone_names_raise_validation_error(bad_tz):
    with pytest.raises(CalendarValidationError):
        expand_recurrence_set(
            item_start="2026-12-01T09:00:00",
            item_end=None,
            all_day=False,
            timezone_name=bad_tz,
            rrule="FREQ=DAILY;COUNT=2",
            rdate=None,
            exdate=None,
            window_start="2026-12-01T00:00:00Z",
            window_end="2026-12-05T00:00:00Z",
        )


def test_rrule_validation_and_wkst_behavior():
    with pytest.raises(CalendarValidationError):
        LocalRecurrenceRule.from_rrule("FREQ=MONTHLY;BYDAY=2MO;BYSETPOS=1", strict=True)
    with pytest.raises(CalendarValidationError):
        LocalRecurrenceRule.from_rrule("FREQ=YEARLY", strict=True)
    with pytest.raises(CalendarValidationError):
        LocalRecurrenceRule.from_rrule("FREQ=DAILY;INTERVAL=0", strict=True)
    with pytest.raises(CalendarValidationError):
        LocalRecurrenceRule.from_rrule("FREQ=DAILY;COUNT=3;UNTIL=2026-12-10T00:00:00Z")

    # WKST=SU groups Sun Dec 6..Sat Dec 12 as week 0 and Sun Dec 20..Sat Dec 26 as week 1
    su_res = expand_recurrence_set(
        item_start="2026-12-07T09:00:00+00:00",  # Monday
        item_end=None,
        all_day=False,
        timezone_name="UTC",
        rrule="FREQ=WEEKLY;INTERVAL=2;WKST=SU;BYDAY=MO,SU;COUNT=3",
        rdate=None,
        exdate=None,
        window_start="2026-12-01T00:00:00+00:00",
        window_end="2026-12-31T00:00:00+00:00",
    )
    assert [o.start_at.date().isoformat() for o in su_res.occurrences] == [
        "2026-12-07",
        "2026-12-20",
        "2026-12-21",
    ]

    # WKST=MO groups Mon Dec 7..Sun Dec 13 as week 0 and Mon Dec 21..Sun Dec 27 as week 1
    mo_res = expand_recurrence_set(
        item_start="2026-12-07T09:00:00+00:00",
        item_end=None,
        all_day=False,
        timezone_name="UTC",
        rrule="FREQ=WEEKLY;INTERVAL=2;WKST=MO;BYDAY=MO,SU;COUNT=3",
        rdate=None,
        exdate=None,
        window_start="2026-12-01T00:00:00+00:00",
        window_end="2026-12-31T00:00:00+00:00",
    )
    assert [o.start_at.date().isoformat() for o in mo_res.occurrences] == [
        "2026-12-07",
        "2026-12-13",
        "2026-12-21",
    ]


def test_monthly_month_end_clamping_and_leap_year_seeking():
    # Jan 31 clamps cleanly in Feb (non-leap 28, leap 29) and Apr (30) without decaying Mar 31
    res = expand_recurrence_set(
        item_start="2024-01-31",
        item_end="2024-02-01",
        all_day=True,
        timezone_name="UTC",
        rrule="FREQ=MONTHLY;COUNT=4",
        rdate=None,
        exdate=None,
        window_start="2024-01-01",
        window_end="2024-06-01",
    )
    assert res.partial is False
    assert [(o.start_at.isoformat(), o.end_at.isoformat()) for o in res.occurrences] == [
        ("2024-01-31", "2024-02-01"),
        ("2024-02-29", "2024-03-01"),
        ("2024-03-31", "2024-04-01"),
        ("2024-04-30", "2024-05-01"),
    ]

    # Seeking across multiple years keeps exact monthly occurrence_index
    seek_res = expand_recurrence_set(
        item_start="2020-01-31",
        item_end=None,
        all_day=True,
        timezone_name="UTC",
        rrule="FREQ=MONTHLY;UNTIL=2026-04-30",
        rdate=None,
        exdate=None,
        window_start="2026-01-01",
        window_end="2026-06-01",
    )
    assert [(o.occurrence_index, o.start_at.isoformat()) for o in seek_res.occurrences] == [
        (72, "2026-01-31"),
        (73, "2026-02-28"),
        (74, "2026-03-31"),
        (75, "2026-04-30"),
    ]


def test_dst_transitions_preserve_wall_clock_and_handle_spring_gap():
    # US spring forward: 2026-03-08 02:00 -> 03:00 in America/Los_Angeles
    res = expand_recurrence_set(
        item_start="2026-03-07T09:00:00-08:00",
        item_end="2026-03-07T10:00:00-08:00",
        all_day=False,
        timezone_name="America/Los_Angeles",
        rrule="FREQ=DAILY;COUNT=3",
        rdate=None,
        exdate=None,
        window_start="2026-03-07T00:00:00-08:00",
        window_end="2026-03-10T00:00:00-07:00",
    )
    assert [(o.start_at.isoformat(), o.end_at.isoformat()) for o in res.occurrences] == [
        ("2026-03-07T09:00:00-08:00", "2026-03-07T10:00:00-08:00"),
        ("2026-03-08T09:00:00-07:00", "2026-03-08T10:00:00-07:00"),
        ("2026-03-09T09:00:00-07:00", "2026-03-09T10:00:00-07:00"),
    ]

    # Nonexistent wall-clock time during 02:00-03:00 gap advances cleanly to valid 03:30-07:00
    gap_res = expand_recurrence_set(
        item_start="2026-03-07T02:30:00",
        item_end="2026-03-07T03:00:00",
        all_day=False,
        timezone_name="America/Los_Angeles",
        rrule="FREQ=DAILY;COUNT=2",
        rdate=None,
        exdate=None,
        window_start="2026-03-07T00:00:00-08:00",
        window_end="2026-03-09T00:00:00-07:00",
    )
    assert [o.start_at.isoformat() for o in gap_res.occurrences] == [
        "2026-03-07T02:30:00-08:00",
        "2026-03-08T03:30:00-07:00",
    ]


@pytest.mark.asyncio
async def test_agenda_view_merges_links_offsets_provider_readonly_and_projections(tmp_path):
    db = LocalCalendarDB(tmp_path / "agenda.db")
    try:
        cal_la = db.create_calendar(name="Personal", timezone="America/Los_Angeles")
        cal_utc = db.create_calendar(name="Ops", timezone="UTC")

        # Naive timestamp inherits item/calendar timezone
        naive_todo = db.create_item(
            calendar_id=cal_la.id,
            kind="todo",
            title="Submit Expense",
            due_at="2026-12-08T09:00:00",
        )
        # Explicit offset preserved
        explicit_event = db.create_item(
            calendar_id=cal_utc.id,
            kind="event",
            title="East Coast Call",
            start_at="2026-12-08T09:00:00-05:00",
            end_at="2026-12-08T10:00:00-05:00",
            source_owner="provider",
            provider_owned=True,
        )
        db.create_link(explicit_event.id, target_type="note", target_id="n-12", label="Notes")

        # Recurring event with ID format and link inheritance
        recurring = db.create_item(
            calendar_id=cal_utc.id,
            kind="event",
            title="Daily Standup",
            start_at="2026-12-08T15:00:00+00:00",
            end_at="2026-12-08T15:15:00+00:00",
            recurrence={"rrule": "FREQ=DAILY;COUNT=2"},
        )

        # Next-week all-day item must not bleed into current LA week
        db.create_item(
            calendar_id=cal_utc.id,
            kind="event",
            title="Next Week All-Day",
            start_at="2026-12-14",
            end_at="2026-12-15",
            all_day=True,
        )

        async def _stub_loader(win_start: datetime, win_end: datetime):
            assert win_start < win_end
            return (
                [
                    CalendarViewItemResponse(
                        id="projection:scheduled_task:rem-1",
                        title="Projected Reminder",
                        kind="event",
                        source_owner="linked_projection",
                        start_at="2026-12-08T14:30:00+00:00",
                        read_only_reason="linked_projection",
                        link=CalendarViewLinkResponse(
                            target_type="scheduled_task",
                            target_id="rem-1",
                            label="Once",
                        ),
                    )
                ],
                ["Projection note"],
            )

        svc = CalendarViewService(db=db, scheduled_tasks_loader=_stub_loader)
        agenda = await svc.agenda(
            "2026-12-08T00:00:00+00:00",
            "2026-12-10T00:00:00+00:00",
        )
        assert agenda.partial is True
        assert agenda.warnings == ["Projection note"]

        by_id = {item.id: item for item in agenda.items}
        assert f"calendar_item:{naive_todo.id}" in by_id
        assert by_id[f"calendar_item:{naive_todo.id}"].due_at == "2026-12-08T09:00:00-08:00"

        prov = by_id[f"calendar_item:{explicit_event.id}"]
        assert prov.start_at == "2026-12-08T09:00:00-05:00"
        assert prov.read_only_reason == "provider"
        assert len(prov.links) == 1 and prov.links[0].target_id == "n-12"

        occ_ids = [item.id for item in agenda.items if item.calendar_item_id == recurring.id]
        assert occ_ids == [
            f"calendar_item:{recurring.id}:occurrence:0:2026-12-08T15:00:00+00:00",
            f"calendar_item:{recurring.id}:occurrence:1:2026-12-09T15:00:00+00:00",
        ]

        # Chronological ordering across mixed offsets:
        # 14:00Z (-05:00 09:00) -> 14:30Z (projection) -> 15:00Z (standup 0) -> 17:00Z (-08:00 09:00 todo) -> 2026-12-09T15:00Z
        assert [item.id for item in agenda.items] == [
            f"calendar_item:{explicit_event.id}",
            "projection:scheduled_task:rem-1",
            f"calendar_item:{recurring.id}:occurrence:0:2026-12-08T15:00:00+00:00",
            f"calendar_item:{naive_todo.id}",
            f"calendar_item:{recurring.id}:occurrence:1:2026-12-09T15:00:00+00:00",
        ]

        # Calendar & scheduled_tasks filters work; next week's all-day stays out of Dec 7 LA week
        week_la = await svc.week(
            week_start="2026-12-07",
            timezone="America/Los_Angeles",
            filters=CalendarViewFilters(
                calendar_ids=[cal_utc.id],
                include_scheduled_tasks=False,
            ),
        )
        assert week_la.partial is False
        assert "Next Week All-Day" not in [i.title for i in week_la.items]
        assert all(i.calendar_id == cal_utc.id for i in week_la.items)
        assert f"calendar_item:{naive_todo.id}" not in [i.id for i in week_la.items]
    finally:
        db.close()


def test_rdate_without_rrule_and_fall_back_dst():
    # RDATE + EXDATE without an RRULE evaluates base anchor plus explicit RDATEs
    res = expand_recurrence_set(
        item_start="2026-12-01T09:00:00+00:00",
        item_end=None,
        all_day=False,
        timezone_name="UTC",
        rrule=None,
        rdate=["2026-12-05T09:00:00+00:00", "2026-12-06T09:00:00+00:00"],
        exdate=["2026-12-01T09:00:00+00:00", "2026-12-06T09:00:00+00:00"],
        window_start="2026-12-01T00:00:00+00:00",
        window_end="2026-12-10T00:00:00+00:00",
    )
    assert res.partial is False
    assert [o.start_at.isoformat() for o in res.occurrences] == ["2026-12-05T09:00:00+00:00"]

    # US fall back: 2026-11-01 02:00 PDT (-07:00) -> 01:00 PST (-08:00)
    fall_res = expand_recurrence_set(
        item_start="2026-10-31T09:00:00-07:00",
        item_end="2026-10-31T10:00:00-07:00",
        all_day=False,
        timezone_name="America/Los_Angeles",
        rrule="FREQ=DAILY;COUNT=2",
        rdate=None,
        exdate=None,
        window_start="2026-10-31T00:00:00-07:00",
        window_end="2026-11-02T00:00:00-08:00",
    )
    assert [o.start_at.isoformat() for o in fall_res.occurrences] == [
        "2026-10-31T09:00:00-07:00",
        "2026-11-01T09:00:00-08:00",
    ]


@pytest.mark.asyncio
async def test_view_service_caps_at_2000_handles_failing_loader_and_tombstones(tmp_path):
    db = LocalCalendarDB(tmp_path / "cap.db")
    try:
        cal = db.create_calendar(name="Busy", timezone="UTC")
        for idx in range(6):
            db.create_item(
                calendar_id=cal.id,
                kind="event",
                title=f"Daily {idx}",
                start_at=f"2020-01-01T0{idx}:00:00+00:00",
                end_at=f"2020-01-01T0{idx}:15:00+00:00",
                recurrence={"rrule": "FREQ=DAILY"},
            )
        tombstone = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Tombstoned",
            start_at="2026-06-01T12:00:00+00:00",
            source_owner="provider",
            provider_owned=True,
            remote_deleted_at="2026-06-01T10:00:00+00:00",
        )

        async def _broken_loader(_start: datetime, _end: datetime):
            raise RuntimeError("scheduler offline")

        svc = CalendarViewService(db=db, scheduled_tasks_loader=_broken_loader)
        view = await svc.agenda(
            "2026-01-01T00:00:00+00:00",
            "2026-12-31T00:00:00+00:00",
            filters=CalendarViewFilters(include_provider_tombstones=True),
        )
        assert view.partial is True
        assert any("2000" in w for w in view.warnings)
        assert any("scheduler offline" in w for w in view.warnings)
        # 2000 recurring occurrences + 1 non-recurring tombstone
        assert len([i for i in view.items if i.recurrence_id is not None]) == 2000
        assert any(i.calendar_item_id == tombstone.id for i in view.items)

        with pytest.raises(CalendarValidationError):
            await svc.week("2026-12-07", timezone="Not/A_Zone")
    finally:
        db.close()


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
                    "schedule": {
                        "kind": "one_time",
                        "run_at": "2026-12-09T10:00:00+00:00",
                        "timezone": "UTC",
                    },
                },
                {
                    "id": "auto-paused",
                    "owner_id": "local",
                    "name": "Paused Digest",
                    "description": None,
                    "lifecycle": "paused",
                    "schedule": {
                        "kind": "one_time",
                        "run_at": "2026-12-09T11:00:00+00:00",
                        "timezone": "UTC",
                    },
                },
                {
                    "id": "auto-server",
                    "owner_id": "server:7",
                    "name": "Server Digest",
                    "description": None,
                    "lifecycle": "configured",
                    "schedule": {
                        "kind": "one_time",
                        "run_at": "2026-12-09T12:00:00+00:00",
                        "timezone": "UTC",
                    },
                },
            ]
        )

    async def list_tasks(self, owner_id="local", *, include_projections=True):
        assert owner_id == "local"
        assert include_projections is True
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
                id="rem-disabled",
                owner_id="local",
                title="Disabled reminder",
                body=None,
                enabled=False,
                next_run_at=datetime(2026, 12, 8, 16, 30, tzinfo=timezone.utc),
                last_run_at=None,
                timezone="UTC",
                schedule_kind="one_time",
            ),
            SimpleNamespace(
                id="rem-outside",
                owner_id="local",
                title="Next month reminder",
                body=None,
                enabled=True,
                next_run_at=datetime(2027, 1, 8, 16, 0, tzinfo=timezone.utc),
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
            metadata={"origin": "caldav"},
        )
        with pytest.raises(CalendarReadOnlyError):
            await svc.update_item(prov.id, CalendarItemUpdateRequest(title="Hacked"))
        with pytest.raises(CalendarReadOnlyError):
            await svc.delete_item(prov.id)

        # Tags, annotations, links, and copy remain allowed on provider items
        tagged = await svc.update_local_tags(prov.id, CalendarLocalTagsUpdateRequest(tags=["external"]))
        assert "external" in tagged.local_tags
        ann = await svc.create_annotation(
            prov.id, CalendarAnnotationCreateRequest(body="Bring slides", tags=["prep"])
        )
        assert ann.body == "Bring slides"
        anns = await svc.list_annotations(prov.id)
        assert [a.id for a in anns.items] == [ann.id]

        lnk = await svc.create_link(
            prov.id, CalendarLinkCreateRequest(target_type="note", target_id="note-7", label="Agenda")
        )
        assert [row.id for row in (await svc.list_links(prov.id)).items] == [lnk.id]
        assert (await svc.delete_link(prov.id, lnk.id)).removed == 1

        copied = await svc.copy_item(prov.id, CalendarItemCopyRequest(title="Local Copy"))
        assert copied.source_owner == "tldw" and copied.provider_owned is False
        assert copied.copied_from_item_id == prov.id
        assert "external" in copied.local_tags
        assert copied.metadata == {"origin": "caldav"}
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
        assert "projection:scheduled_task:rem-disabled" not in proj_ids
        assert "projection:scheduled_task:rem-outside" not in proj_ids
        assert "projection:scheduled_task:auto-paused" not in proj_ids
        assert "projection:scheduled_task:auto-server" not in proj_ids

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
        assert sched.created_reminders[0][1]["link_id"] == str(item.id)
        assert "calendar_item_id" not in sched.created_reminders[0][1]
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_local_service_lazy_init_tz_inheritance_sparse_patch_and_recurrence_validation(tmp_path):
    db_path = tmp_path / "lazy_cal.db"
    svc = LocalCalendarService(db_path=db_path)
    try:
        assert not db_path.exists()
        svc.close()
        assert not db_path.exists()

        cal = await svc.create_calendar({"name": "Work", "timezone": "America/Los_Angeles"})
        assert db_path.exists()
        cal_again = await svc.ensure_default_calendar(timezone="UTC")
        assert cal_again.id == cal.id
        assert (await svc.list_calendars()).total == 1

        # Reject invalid/complex RRULE strictly before creating an item
        with pytest.raises(CalendarValidationError):
            await svc.create_item(
                {
                    "calendar_id": cal.id,
                    "kind": "event",
                    "title": "Bad Recurrence",
                    "start_at": "2026-12-08T09:00:00",
                    "recurrence": {"rrule": "FREQ=MONTHLY;BYDAY=2MO;BYSETPOS=1"},
                }
            )
        assert (await svc.get_agenda("2026-12-08T00:00:00Z", "2026-12-09T00:00:00Z", include_scheduled_tasks=False)).items == []

        # Inherit parent calendar timezone when omitted and store recurrence atomically
        created = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Standup",
                "start_at": "2026-12-08T09:00:00",
                "end_at": "2026-12-08T09:30:00",
                "local_tags": ["team"],
                "recurrence": {"rrule": "FREQ=DAILY;COUNT=2"},
            }
        )
        assert created.timezone == "America/Los_Angeles"
        assert created.recurrence is not None and created.recurrence.rrule == "FREQ=DAILY;COUNT=2"

        # Sparse patch preserves unset recurrence and timestamps
        patched = await svc.update_item(created.id, {"title": "Daily Standup"})
        assert patched.title == "Daily Standup"
        assert patched.start_at == "2026-12-08T09:00:00"
        assert patched.recurrence is not None and patched.recurrence.rrule == "FREQ=DAILY;COUNT=2"

        # Update recurrence via CalendarRecurrenceRequest without touching item fields
        upserted = await svc.update_item(
            created.id,
            CalendarItemUpdateRequest(
                recurrence=CalendarRecurrenceRequest(rrule="FREQ=WEEKLY;BYDAY=TU;COUNT=3")
            ),
        )
        assert upserted.title == "Daily Standup"
        assert upserted.recurrence is not None and upserted.recurrence.rrule == "FREQ=WEEKLY;BYDAY=TU;COUNT=3"

        # Invalid sparse update is rejected cleanly
        with pytest.raises(CalendarValidationError):
            await svc.update_item(created.id, {"start_at": None})

        # Cross-calendar copy clones recurrence and preserves source timezone when item.timezone was None
        cal2 = await svc.create_calendar({"name": "Archive", "timezone": "UTC"})
        no_tz_src = svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="LA Floating",
            start_at="2026-12-08T11:00:00",
            recurrence={"rrule": "FREQ=DAILY;COUNT=2"},
        )
        copied_cross = await svc.copy_item(
            no_tz_src.id, CalendarItemCopyRequest(target_calendar_id=cal2.id)
        )
        assert copied_cross.calendar_id == cal2.id
        assert copied_cross.timezone == "America/Los_Angeles"
        assert copied_cross.recurrence is not None and copied_cross.recurrence.rrule == "FREQ=DAILY;COUNT=2"

        # Explicit recurrence=None removes recurrence
        cleared = await svc.update_item(created.id, CalendarItemUpdateRequest(recurrence=None))
        assert cleared.recurrence is None

        # Replacing local_tags on a tldw item removes old tags cleanly
        retagged = await svc.update_local_tags(created.id, {"tags": ["ops"]})
        assert retagged.local_tags == ["ops"]

        # Deleting removes item from subsequent queries
        assert (await svc.delete_item(created.id)).deleted is True
        with pytest.raises(CalendarItemNotFound):
            await svc.get_item(created.id)
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_local_service_integrates_with_real_scheduling_service(tmp_path):
    from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
    from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService

    sched_db = ScheduledTasksDB(tmp_path / "sched_real.db")
    sched_svc = SchedulingService(sched_db, runtime_source="local")
    svc = LocalCalendarService(
        db_path=tmp_path / "cal_real.db",
        scheduling_service_provider=lambda: sched_svc,
    )
    try:
        cal = await svc.ensure_default_calendar(timezone="UTC")
        prov = svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Provider Webinar",
            start_at="2026-12-08T18:00:00+00:00",
            source_owner="provider",
            provider_owned=True,
        )

        # Reminder handoff on provider item succeeds through real SchedulingService (extra='forbid')
        rem_res = await svc.create_reminder(
            {
                "calendar_item_id": prov.id,
                "title": "Join Webinar",
                "schedule_kind": "one_time",
                "run_at": "2026-12-08T17:45:00+00:00",
                "timezone": "UTC",
            }
        )
        assert rem_res.calendar_item_id == prov.id
        assert rem_res.projection.link_id == str(prov.id)

        # Server-scoped reminder and paused automation stay hidden; configured local automation projects
        sched_db.create_reminder_task(
            owner_id="server:99",
            title="Server Reminder",
            schedule_kind="one_time",
            run_at="2026-12-08T19:00:00+00:00",
            next_run_at="2026-12-08T19:00:00+00:00",
            timezone="UTC",
            enabled=True,
        )
        auto_id = sched_db.create_automation_definition(
            owner_id="local",
            family="recurring_question",
            name="Morning Brief",
            lifecycle="configured",
            schedule={"kind": "one_time", "run_at": "2026-12-09T09:00:00+00:00", "timezone": "UTC"},
        )
        paused_id = sched_db.create_automation_definition(
            owner_id="local",
            family="recurring_question",
            name="Paused Brief",
            lifecycle="paused",
            schedule={"kind": "one_time", "run_at": "2026-12-09T10:00:00+00:00", "timezone": "UTC"},
        )

        agenda = await svc.get_agenda("2026-12-08T00:00:00+00:00", "2026-12-10T00:00:00+00:00")
        assert agenda.partial is False
        proj_ids = [i.id for i in agenda.items if i.source_owner == "linked_projection"]
        assert f"projection:scheduled_task:{rem_res.scheduled_task.id}" in proj_ids
        assert f"projection:scheduled_task:{auto_id}" in proj_ids
        assert f"projection:scheduled_task:{paused_id}" not in proj_ids
        assert not any("Server Reminder" == i.title for i in agenda.items)
    finally:
        svc.close()
        sched_db.close()


@pytest.mark.asyncio
async def test_local_service_scheduler_degradation_and_policy_enforcement(tmp_path):
    class _BrokenScheduler:
        db = SimpleNamespace(list_automation_definitions=lambda owner_id=None: (_ for _ in ()).throw(RuntimeError("db error")))

        async def list_tasks(self, owner_id="local", *, include_projections=True):
            raise RuntimeError("scheduler down")

    svc_broken = LocalCalendarService(
        db_path=tmp_path / "broken.db",
        scheduling_service_provider=lambda: _BrokenScheduler(),
    )
    try:
        cal = await svc_broken.ensure_default_calendar(timezone="UTC")
        item = await svc_broken.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Local Only",
                start_at="2026-12-08T12:00:00+00:00",
            )
        )
        week = await svc_broken.get_week("2026-12-07", timezone="UTC")
        assert week.partial is True
        assert week.warnings
        assert [i.calendar_item_id for i in week.items] == [item.id]
    finally:
        svc_broken.close()

    svc_no_sched = LocalCalendarService(db_path=tmp_path / "nosched.db")
    try:
        cal = await svc_no_sched.ensure_default_calendar(timezone="UTC")
        item = await svc_no_sched.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Reminder Target",
                start_at="2026-12-08T12:00:00+00:00",
            )
        )
        with pytest.raises(CalendarError):
            await svc_no_sched.create_reminder(
                CalendarReminderCreateRequest(
                    calendar_item_id=item.id,
                    title="Ping",
                    schedule_kind="one_time",
                    run_at="2026-12-08T11:45:00+00:00",
                )
            )
        with pytest.raises(CalendarItemNotFound):
            await svc_no_sched.create_reminder(
                CalendarReminderCreateRequest(
                    calendar_item_id=99999,
                    title="Missing",
                    schedule_kind="one_time",
                    run_at="2026-12-08T11:45:00+00:00",
                )
            )
    finally:
        svc_no_sched.close()

    # Policy enforcer checks calendar.*.local action IDs
    seen_actions: list[str] = []

    class _AllowEnforcer:
        def require_allowed(self, *, action_id: str) -> None:
            seen_actions.append(action_id)

    class _DenyUiEnforcer:
        def require_ui_action_allowed(self, *, action_id: str) -> PolicyDecision:
            return PolicyDecision(
                allowed=False,
                reason_code="authority_denied",
                user_message=f"Denied {action_id}",
                effective_source="local",
                authority_owner="local",
            )

    svc_pol = LocalCalendarService(db_path=tmp_path / "pol.db", policy_enforcer=_AllowEnforcer())
    try:
        await svc_pol.list_calendars()
        await svc_pol.create_calendar({"name": "Pol", "timezone": "UTC"})
        assert seen_actions == ["calendar.calendars.list.local", "calendar.calendars.create.local"]
    finally:
        svc_pol.close()

    svc_deny = LocalCalendarService(db_path=tmp_path / "deny.db", policy_enforcer=_DenyUiEnforcer())
    try:
        with pytest.raises(PolicyDeniedError) as exc_info:
            await svc_deny.list_calendars()
        assert exc_info.value.action_id == "calendar.calendars.list.local"
    finally:
        svc_deny.close()


@pytest.mark.asyncio
async def test_local_service_update_item_and_local_tags_roll_back_atomically(tmp_path):
    import sqlite3

    svc = LocalCalendarService(db_path=tmp_path / "atomic.db")
    try:
        cal = await svc.ensure_default_calendar(timezone="UTC")
        created = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Original",
                "start_at": "2026-12-08T09:00:00+00:00",
                "local_tags": ["initial"],
                "recurrence": {"rrule": "FREQ=DAILY;COUNT=2"},
            }
        )
        await svc.update_local_tags(created.id, {"tags": ["initial", "pin"]})

        # Abort on recurrence update inside DB; single transaction must roll back item + tag overlay
        with svc.db.transaction() as conn:
            conn.execute(
                """
                CREATE TRIGGER abort_rec_update
                BEFORE UPDATE ON calendar_recurrences
                BEGIN
                    SELECT RAISE(ABORT, 'simulated recurrence failure');
                END
                """
            )
        try:
            with pytest.raises(sqlite3.IntegrityError):
                await svc.update_item(
                    created.id,
                    {
                        "title": "Torn Title",
                        "local_tags": ["mutated"],
                        "recurrence": {"rrule": "FREQ=WEEKLY;COUNT=4"},
                    },
                )
        finally:
            with svc.db.transaction() as conn:
                conn.execute("DROP TRIGGER IF EXISTS abort_rec_update")

        fetched = await svc.get_item(created.id)
        assert fetched.title == "Original"
        assert fetched.local_tags == ["initial", "pin"]
        assert fetched.recurrence is not None and fetched.recurrence.rrule == "FREQ=DAILY;COUNT=2"

        # Abort on calendar_items update during update_local_tags; overlay insert/update must roll back
        with svc.db.transaction() as conn:
            conn.execute(
                """
                CREATE TRIGGER abort_item_tags_sync
                BEFORE UPDATE ON calendar_items
                BEGIN
                    SELECT RAISE(ABORT, 'simulated item sync failure');
                END
                """
            )
        try:
            with pytest.raises(sqlite3.IntegrityError):
                await svc.update_local_tags(created.id, {"tags": ["partial-leak"]})
        finally:
            with svc.db.transaction() as conn:
                conn.execute("DROP TRIGGER IF EXISTS abort_item_tags_sync")

        after_tags = await svc.get_item(created.id)
        assert after_tags.local_tags == ["initial", "pin"]
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_local_service_isolates_malformed_projection_rows_per_row(tmp_path):
    class _MixedQualityScheduler:
        db = SimpleNamespace(
            list_automation_definitions=lambda owner_id=None: [
                {
                    "id": "auto-bad",
                    "owner_id": "local",
                    "name": "Corrupt Automation",
                    "lifecycle": "configured",
                    "next_run_at": "not-a-timestamp",
                },
                {
                    "id": "auto-good",
                    "owner_id": "local",
                    "name": "Healthy Automation",
                    "lifecycle": "configured",
                    "schedule": {
                        "kind": "one_time",
                        "run_at": "2026-12-09T10:00:00+00:00",
                        "timezone": "UTC",
                    },
                },
            ]
        )

        async def list_tasks(self, owner_id="local", *, include_projections=True):
            return [
                SimpleNamespace(
                    id="rem-bad",
                    owner_id="local",
                    title="Corrupt Reminder",
                    enabled=True,
                    next_run_at="bogus-date",
                    timezone="UTC",
                    schedule_kind="one_time",
                ),
                SimpleNamespace(
                    id="rem-good",
                    owner_id="local",
                    title="Healthy Reminder",
                    enabled=True,
                    next_run_at=datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc),
                    last_run_at=None,
                    timezone="UTC",
                    schedule_kind="one_time",
                ),
            ]

    svc = LocalCalendarService(
        db_path=tmp_path / "mixed_proj.db",
        scheduling_service_provider=lambda: _MixedQualityScheduler(),
    )
    try:
        agenda = await svc.get_agenda("2026-12-08T00:00:00+00:00", "2026-12-10T00:00:00+00:00")
        assert agenda.partial is True
        proj_ids = [i.id for i in agenda.items if i.source_owner == "linked_projection"]
        assert "projection:scheduled_task:rem-good" in proj_ids
        assert "projection:scheduled_task:auto-good" in proj_ids
        assert any("rem-bad" in w for w in agenda.warnings)
        assert any("auto-bad" in w for w in agenda.warnings)
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_local_service_create_reminder_rejects_date_only_run_at_and_maps_validation_errors(tmp_path):
    from pydantic import BaseModel, ValidationError as PydanticValidationError

    class _DummyModel(BaseModel):
        count: int

    class _ValidatingScheduler:
        def __init__(self):
            self.calls = 0

        async def create_reminder(self, payload, *, owner_id=None):
            self.calls += 1
            try:
                _DummyModel(count="not-an-int")  # type: ignore[arg-type]
            except PydanticValidationError as exc:
                raise exc

    sched = _ValidatingScheduler()
    svc = LocalCalendarService(
        db_path=tmp_path / "rem_val.db",
        scheduling_service_provider=lambda: sched,
    )
    try:
        cal = await svc.ensure_default_calendar(timezone="UTC")
        item = await svc.create_item(
            CalendarItemCreateRequest(
                calendar_id=cal.id,
                kind="event",
                title="Target",
                start_at="2026-12-08T18:00:00+00:00",
            )
        )

        # Date-only run_at is rejected locally as CalendarValidationError before calling scheduler
        with pytest.raises(CalendarValidationError):
            await svc.create_reminder(
                CalendarReminderCreateRequest(
                    calendar_item_id=item.id,
                    title="Date-only reminder",
                    schedule_kind="one_time",
                    run_at="2026-12-08",
                )
            )
        assert sched.calls == 0

        # ValidationError / ValueError from scheduling_service maps to CalendarValidationError (not bare CalendarError)
        with pytest.raises(CalendarValidationError):
            await svc.create_reminder(
                CalendarReminderCreateRequest(
                    calendar_item_id=item.id,
                    title="Bad downstream validation",
                    schedule_kind="one_time",
                    run_at="2026-12-08T17:45:00+00:00",
                )
            )
        assert sched.calls == 1
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_view_service_agenda_and_week_include_todo_with_due_at_inside_window(tmp_path):
    db = LocalCalendarDB(tmp_path / "due_view.db")
    try:
        cal = db.create_calendar(name="Tasks", timezone="UTC")
        todo = db.create_item(
            calendar_id=cal.id,
            kind="todo",
            title="Submit quarterly report",
            start_at="2026-12-01T09:00:00+00:00",
            end_at=None,
            due_at="2026-12-10T15:00:00+00:00",
        )
        all_day_todo = db.create_item(
            calendar_id=cal.id,
            kind="todo",
            title="Renew passport",
            start_at="2026-11-25",
            end_at=None,
            due_at="2026-12-11",
            all_day=True,
        )
        svc = CalendarViewService(db=db)
        agenda = await svc.agenda(
            "2026-12-07T00:00:00+00:00",
            "2026-12-14T00:00:00+00:00",
        )
        agenda_ids = {i.calendar_item_id for i in agenda.items}
        assert todo.id in agenda_ids
        assert all_day_todo.id in agenda_ids

        week = await svc.week("2026-12-07", timezone="UTC")
        week_ids = {i.calendar_item_id for i in week.items}
        assert todo.id in week_ids
        assert all_day_todo.id in week_ids
    finally:
        db.close()


@pytest.mark.asyncio
async def test_local_service_skips_dormant_transfer_states_and_reads_local_projections_under_server_owner(
    tmp_path,
):
    class _ProjectionStub:
        def __init__(self, job_id: str, title: str, when: datetime):
            self.calls: list[str] = []
            self._job_id = job_id
            self._title = title
            self._when = when

        def list_jobs(self, owner_id: str = "local"):
            self.calls.append(owner_id)
            return [
                SimpleNamespace(
                    id=self._job_id,
                    owner_id=owner_id,
                    title=self._title,
                    enabled=True,
                    next_run_at=self._when,
                    last_run_at=None,
                    timezone="UTC",
                    type="watchlist",
                )
            ]

    class _ServerOwnedRealLikeScheduler:
        def __init__(self):
            self.owner_id = "server:srv-1"
            self.list_tasks_calls: list[tuple[str | None, bool]] = []
            self.watchlist_projection = _ProjectionStub(
                "wl-1",
                "Local Watchlist Check",
                datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc),
            )
            self.briefing_projection = _ProjectionStub(
                "br-1",
                "Morning Briefing",
                datetime(2026, 12, 8, 13, 0, tzinfo=timezone.utc),
            )
            self.dreams_projection = _ProjectionStub(
                "dr-1",
                "Nightly Dreams",
                datetime(2026, 12, 8, 14, 0, tzinfo=timezone.utc),
            )
            self.db = SimpleNamespace(
                list_automation_definitions=lambda owner_id=None: [
                    {
                        "id": "auto-active",
                        "owner_id": "local",
                        "name": "Active Local Auto",
                        "lifecycle": "active",
                        "transfer_state": "to_server_failed",
                        "schedule": {
                            "kind": "one_time",
                            "run_at": "2026-12-08T15:00:00+00:00",
                            "timezone": "UTC",
                        },
                    },
                    {
                        "id": "auto-sent",
                        "owner_id": "local",
                        "name": "Dormant Sent Auto",
                        "lifecycle": "active",
                        "transfer_state": "to_server_sent",
                        "schedule": {
                            "kind": "one_time",
                            "run_at": "2026-12-08T15:30:00+00:00",
                            "timezone": "UTC",
                        },
                    },
                    {
                        "id": "auto-from-pending",
                        "owner_id": "local",
                        "name": "Dormant Release Auto",
                        "lifecycle": "active",
                        "transfer_state": "from_server_pending",
                        "schedule": {
                            "kind": "one_time",
                            "run_at": "2026-12-08T15:45:00+00:00",
                            "timezone": "UTC",
                        },
                    },
                ]
            )

        async def list_tasks(self, owner_id="local", *, include_projections=True):
            self.list_tasks_calls.append((owner_id, include_projections))
            rows = [
                SimpleNamespace(
                    id="rem-live",
                    owner_id="local",
                    title="Active Reminder",
                    enabled=True,
                    transfer_state="to_server_pending",
                    next_run_at=datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc),
                    last_run_at=None,
                    timezone="UTC",
                    schedule_kind="one_time",
                ),
                SimpleNamespace(
                    id="rem-sent",
                    owner_id="local",
                    title="Dormant Sent Reminder",
                    enabled=True,
                    transfer_state="to_server_sent",
                    next_run_at=datetime(2026, 12, 8, 10, 30, tzinfo=timezone.utc),
                    last_run_at=None,
                    timezone="UTC",
                    schedule_kind="one_time",
                ),
                SimpleNamespace(
                    id="rem-from-pending",
                    owner_id="local",
                    title="Dormant Release Reminder",
                    enabled=True,
                    transfer_state="from_server_pending",
                    next_run_at=datetime(2026, 12, 8, 10, 45, tzinfo=timezone.utc),
                    last_run_at=None,
                    timezone="UTC",
                    schedule_kind="one_time",
                ),
            ]
            if include_projections:
                # Mirror real SchedulingService: stamps self.owner_id ("server:srv-1")!
                rows.extend(self.watchlist_projection.list_jobs(owner_id=self.owner_id))
                rows.extend(self.briefing_projection.list_jobs(owner_id=self.owner_id))
            return rows

    sched = _ServerOwnedRealLikeScheduler()
    svc = LocalCalendarService(
        db_path=tmp_path / "dormant_proj.db",
        scheduling_service_provider=lambda: sched,
    )
    try:
        agenda = await svc.get_agenda(
            "2026-12-08T00:00:00+00:00",
            "2026-12-09T00:00:00+00:00",
        )
        proj_ids = {i.id for i in agenda.items if i.source_owner == "linked_projection"}
        assert sched.list_tasks_calls == [("local", False)]
        assert sched.watchlist_projection.calls == ["local"]
        assert sched.briefing_projection.calls == ["local"]
        assert sched.dreams_projection.calls == ["local"]
        assert proj_ids == {
            "projection:scheduled_task:rem-live",
            "projection:scheduled_task:wl-1",
            "projection:scheduled_task:br-1",
            "projection:scheduled_task:dr-1",
            "projection:scheduled_task:auto-active",
        }
    finally:
        svc.close()


@pytest.mark.parametrize(
    "bad_rrule",
    [
        "FREQ=DAILY;INTERVAL=10001",
        "FREQ=DAILY;INTERVAL=999999999999999",
        "FREQ=WEEKLY;INTERVAL=999999999",
        "FREQ=MONTHLY;INTERVAL=" + "9" * 5000,
    ],
)
def test_rrule_excessive_interval_raises_validation_error(bad_rrule: str) -> None:
    with pytest.raises(CalendarValidationError):
        LocalRecurrenceRule.from_rrule(bad_rrule, strict=True)
    with pytest.raises(CalendarValidationError):
        LocalRecurrenceRule.from_rrule(bad_rrule, strict=False)


def test_rrule_to_rrule_rejects_excessive_interval() -> None:
    with pytest.raises(CalendarValidationError):
        LocalRecurrenceRule(freq="DAILY", interval=100_000).to_rrule()


def test_recurrence_expansion_guards_date_and_timedelta_overflow() -> None:
    # DAILY near date.max must stop cleanly rather than raising OverflowError
    daily = expand_recurrence_set(
        item_start="9999-12-30",
        item_end="9999-12-31",
        all_day=True,
        timezone_name="UTC",
        rrule="FREQ=DAILY;INTERVAL=10",
        rdate=None,
        exdate=None,
        window_start="9999-12-25",
        window_end="9999-12-31",
    )
    assert [o.start_at.isoformat() for o in daily.occurrences] == ["9999-12-30"]

    # MONTHLY near year 9999 must stop cleanly rather than raising ValueError
    monthly = expand_recurrence_set(
        item_start="9999-11-01",
        item_end=None,
        all_day=True,
        timezone_name="UTC",
        rrule="FREQ=MONTHLY;INTERVAL=6",
        rdate=None,
        exdate=None,
        window_start="9999-10-01",
        window_end="9999-12-31",
    )
    assert [o.start_at.isoformat() for o in monthly.occurrences] == ["9999-11-01"]

    # WEEKLY near date.max must stop cleanly rather than raising OverflowError
    weekly = expand_recurrence_set(
        item_start="9999-12-25",
        item_end=None,
        all_day=True,
        timezone_name="UTC",
        rrule="FREQ=WEEKLY;INTERVAL=2",
        rdate=None,
        exdate=None,
        window_start="9999-12-20",
        window_end="9999-12-31",
    )
    assert [o.start_at.isoformat() for o in weekly.occurrences] == ["9999-12-25"]

    # WEEKLY anchored in date.max week with trailing BYDAY offsets (SA/SU past 9999-12-31)
    from tldw_chatbook.Calendar_Interop.recurrence import count_rule_occurrences_before

    weekly_edge_th = expand_recurrence_set(
        item_start="9999-12-30",
        item_end=None,
        all_day=True,
        timezone_name="UTC",
        rrule="FREQ=WEEKLY;BYDAY=TH,FR,SA,SU",
        rdate=None,
        exdate=None,
        window_start="9999-12-25",
        window_end="9999-12-31",
    )
    assert [o.start_at.isoformat() for o in weekly_edge_th.occurrences] == ["9999-12-30"]
    weekly_edge_fr = expand_recurrence_set(
        item_start="9999-12-31",
        item_end=None,
        all_day=True,
        timezone_name="UTC",
        rrule="FREQ=WEEKLY;BYDAY=FR,SA,SU",
        rdate=None,
        exdate=None,
        window_start="9999-12-25",
        window_end="9999-12-31",
    )
    assert weekly_edge_fr.occurrences == []
    assert (
        count_rule_occurrences_before(
            LocalRecurrenceRule.from_rrule("FREQ=WEEKLY;BYDAY=TH,FR,SA,SU"),
            anchor_start="9999-12-30",
            split_start="9999-12-31",
            all_day=True,
            tz=timezone.utc,
            civil_tz=timezone.utc,
        )
        == 1
    )

    # Huge duration_days underflowing target_date (L510) must not raise OverflowError
    huge_span = expand_recurrence_set(
        item_start="0001-01-01",
        item_end="9999-01-01",
        all_day=True,
        timezone_name="UTC",
        rrule="FREQ=DAILY;INTERVAL=10000;COUNT=1",
        rdate=None,
        exdate=None,
        window_start="2026-01-01",
        window_end="2026-01-10",
    )
    assert len(huge_span.occurrences) == 1


@pytest.mark.asyncio
async def test_view_service_degrades_cleanly_on_malformed_or_overflowing_stored_rrule(
    tmp_path,
) -> None:
    db = LocalCalendarDB(tmp_path / "malformed_rrule.db")
    try:
        cal = db.create_calendar(name="Work", timezone="UTC")
        good = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Good Event",
            start_at="2026-12-08T10:00:00+00:00",
            end_at="2026-12-08T11:00:00+00:00",
        )
        bad = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Bad Stored Rule",
            start_at="2026-12-08T12:00:00+00:00",
            end_at="2026-12-08T13:00:00+00:00",
        )
        # Simulate a malformed / huge-interval RRULE persisted directly in SQLite
        db.upsert_recurrence(
            bad.id,
            rrule="FREQ=DAILY;INTERVAL=999999999999999",
            timezone="UTC",
        )
        svc = CalendarViewService(db=db)
        agenda = await svc.agenda(
            "2026-12-01T00:00:00+00:00",
            "2026-12-31T00:00:00+00:00",
        )
        assert agenda.partial is True
        assert any(str(bad.id) in w for w in agenda.warnings)
        titles = {item.title for item in agenda.items}
        assert good.title in titles
    finally:
        db.close()

