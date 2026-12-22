"""Pure unit tests for Month, Day, and Free-busy Calendar view models."""

from __future__ import annotations

import ast
from datetime import date, datetime
from pathlib import Path
from typing import get_args
from zoneinfo import ZoneInfo

from tldw_chatbook.UI.Calendar.calendar_models import (
    BusyInterval,
    CalendarViewMode,
    DaySchedule,
    DayScheduleSlot,
    FreeBusyDaySummary,
    FreeInterval,
    MonthDayCell,
    build_day_schedule,
    build_free_busy_week,
    build_month_grid,
    month_grid_bounds,
    shift_month,
)
from tldw_chatbook.tldw_api.calendar_schemas import CalendarViewItemResponse


def _make_item(
    item_id: str,
    *,
    title: str = "Item",
    kind: str = "event",
    start_at: str | None = None,
    end_at: str | None = None,
    due_at: str | None = None,
    all_day: bool = False,
    status: str = "confirmed",
    metadata: dict | None = None,
) -> CalendarViewItemResponse:
    return CalendarViewItemResponse.model_validate(
        {
            "id": item_id,
            "title": title,
            "kind": kind,
            "source_owner": "tldw",
            "start_at": start_at,
            "end_at": end_at,
            "due_at": due_at,
            "calendar_id": 1,
            "calendar_item_id": 1,
            "all_day": all_day,
            "status": status,
            "local_tags": [],
            "metadata": metadata or {},
        }
    )


def test_calendar_models_has_zero_textual_imports_and_supports_all_six_view_modes() -> None:
    models_path = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook"
        / "UI"
        / "Calendar"
        / "calendar_models.py"
    )
    tree = ast.parse(models_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("textual")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("textual")

    assert set(get_args(CalendarViewMode)) == {
        "agenda",
        "week",
        "month",
        "day",
        "free_busy",
        "sync",
    }


def test_month_grid_bounds_covers_28_35_and_42_day_months() -> None:
    # 2027-02 starts on Monday and ends on Sunday -> 28 days (4 weeks)
    start_28, end_28 = month_grid_bounds(date(2027, 2, 15))
    assert (start_28, end_28) == (date(2027, 2, 1), date(2027, 2, 28))
    assert (end_28 - start_28).days + 1 == 28
    assert start_28.weekday() == 0
    assert end_28.weekday() == 6

    # 2026-12 starts on Tuesday and ends on Thursday -> 35 days (5 weeks)
    start_35, end_35 = month_grid_bounds(date(2026, 12, 10))
    assert (start_35, end_35) == (date(2026, 11, 30), date(2027, 1, 3))
    assert (end_35 - start_35).days + 1 == 35
    assert start_35.weekday() == 0
    assert end_35.weekday() == 6

    # 2026-08 starts on Saturday and ends on Monday -> 42 days (6 weeks)
    start_42, end_42 = month_grid_bounds(date(2026, 8, 12))
    assert (start_42, end_42) == (date(2026, 7, 27), date(2026, 9, 6))
    assert (end_42 - start_42).days + 1 == 42
    assert start_42.weekday() == 0
    assert end_42.weekday() == 6


def test_shift_month_clamps_month_end_and_crosses_year_boundaries() -> None:
    assert shift_month(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert shift_month(date(2028, 1, 31), 1) == date(2028, 2, 29)
    assert shift_month(date(2026, 3, 31), -1) == date(2026, 2, 28)
    assert shift_month(date(2026, 1, 15), -1) == date(2025, 12, 15)
    assert shift_month(date(2026, 12, 31), 1) == date(2027, 1, 31)
    assert shift_month(date(2026, 1, 31), -13) == date(2024, 12, 31)


def test_build_month_grid_handles_all_day_half_open_and_cross_midnight_timed() -> None:
    items = [
        _make_item(
            "allday-multi",
            title="Offsite",
            start_at="2026-12-21",
            end_at="2026-12-24",
            all_day=True,
        ),
        _make_item(
            "allday-single-none",
            title="Holiday",
            start_at="2026-12-25",
            end_at=None,
            all_day=True,
        ),
        _make_item(
            "allday-single-eq",
            title="Year End",
            start_at="2026-12-26",
            end_at="2026-12-26",
            all_day=True,
        ),
        _make_item(
            "cross-midnight",
            title="Deploy Window",
            start_at="2026-12-21T22:00:00+00:00",
            end_at="2026-12-22T02:00:00+00:00",
        ),
        _make_item(
            "exact-midnight-end",
            title="Late Call",
            start_at="2026-12-27T22:00:00+00:00",
            end_at="2026-12-28T00:00:00+00:00",
        ),
    ]

    weeks = build_month_grid(
        date(2026, 12, 10),
        items,
        "UTC",
        today=date(2026, 12, 22),
    )
    assert len(weeks) == 5
    assert all(len(week) == 7 for week in weeks)

    cells_by_day: dict[date, MonthDayCell] = {
        cell.day: cell for week in weeks for cell in week
    }

    # Spillover & today flags
    assert cells_by_day[date(2026, 11, 30)].in_month is False
    assert cells_by_day[date(2027, 1, 3)].in_month is False
    assert cells_by_day[date(2026, 12, 22)].in_month is True
    assert cells_by_day[date(2026, 12, 22)].is_today is True
    assert cells_by_day[date(2026, 12, 21)].is_today is False

    # Half-open all-day [2026-12-21, 2026-12-24): covers 21, 22, 23 and NOT 24
    for d in (date(2026, 12, 21), date(2026, 12, 22), date(2026, 12, 23)):
        assert "allday-multi" in [it.id for it in cells_by_day[d].items]
    assert "allday-multi" not in [it.id for it in cells_by_day[date(2026, 12, 24)].items]

    # Single-day all-day events (end_at=None and end_at==start_at)
    assert [it.id for it in cells_by_day[date(2026, 12, 25)].items] == ["allday-single-none"]
    assert [it.id for it in cells_by_day[date(2026, 12, 26)].items] == ["allday-single-eq"]

    # Cross-midnight timed event appears on both Dec 21 and Dec 22
    assert "cross-midnight" in [it.id for it in cells_by_day[date(2026, 12, 21)].items]
    assert "cross-midnight" in [it.id for it in cells_by_day[date(2026, 12, 22)].items]

    # Event ending at exact 00:00:00 of Dec 28 does NOT spill onto Dec 28
    assert [it.id for it in cells_by_day[date(2026, 12, 27)].items] == ["exact-midnight-end"]
    assert cells_by_day[date(2026, 12, 28)].items == ()


def test_build_day_schedule_separates_all_day_emits_free_gaps_and_ignores_cancelled_for_gaps() -> None:
    items = [
        _make_item(
            "allday-span",
            title="Summit",
            start_at="2026-12-20",
            end_at="2026-12-23",
            all_day=True,
        ),
        _make_item(
            "allday-ended",
            title="Ended Before Today",
            start_at="2026-12-19",
            end_at="2026-12-21",
            all_day=True,
        ),
        _make_item(
            "standup",
            title="Standup",
            start_at="2026-12-21T09:00:00+00:00",
            end_at="2026-12-21T09:30:00+00:00",
        ),
        # 10-minute gap (09:30-09:40) -> omitted (< 15m)
        _make_item(
            "sync",
            title="Sync",
            start_at="2026-12-21T09:40:00+00:00",
            end_at="2026-12-21T10:00:00+00:00",
        ),
        # Cancelled meeting at 10:00-11:00 -> still displayed, does NOT block free gap
        _make_item(
            "cancelled-meeting",
            title="Cancelled Review",
            start_at="2026-12-21T10:00:00+00:00",
            end_at="2026-12-21T11:00:00+00:00",
            status="cancelled",
        ),
        # Exact 15-minute gap (11:00-11:15) is merged with 10:00-11:00 -> 10:00-11:15 (75m free)
        _make_item(
            "design",
            title="Design",
            start_at="2026-12-21T11:15:00+00:00",
            end_at="2026-12-21T12:00:00+00:00",
        ),
        # Cross-midnight event starting Dec 21 22:00 -> clamped to 22:00-24:00
        _make_item(
            "late-deploy",
            title="Deploy",
            start_at="2026-12-21T22:00:00+00:00",
            end_at="2026-12-22T01:30:00+00:00",
        ),
    ]

    schedule = build_day_schedule(date(2026, 12, 21), items, "UTC")
    assert isinstance(schedule, DaySchedule)
    assert schedule.day == date(2026, 12, 21)
    assert [it.id for it in schedule.all_day_items] == ["allday-span"]

    item_slots = [s for s in schedule.slots if s.kind == "item"]
    free_slots = [s for s in schedule.slots if s.kind == "free"]

    assert [s.item.id for s in item_slots if s.item is not None] == [
        "standup",
        "sync",
        "cancelled-meeting",
        "design",
        "late-deploy",
    ]
    assert item_slots[-1].start_time == "22:00"
    assert item_slots[-1].end_time == "24:00"
    assert item_slots[-1].duration_minutes == 120

    # Free slots: 08:00-09:00 (60m), 10:00-11:15 (75m), 12:00-20:00 (480m); 09:30-09:40 omitted
    assert [(s.start_time, s.end_time, s.duration_minutes) for s in free_slots] == [
        ("08:00", "09:00", 60),
        ("10:00", "11:15", 75),
        ("12:00", "20:00", 480),
    ]
    assert all(isinstance(s, DayScheduleSlot) for s in schedule.slots)

    # Day 2 of the cross-midnight event is clamped to 00:00-01:30 (90m)
    day2 = build_day_schedule(date(2026, 12, 22), items, "UTC")
    day2_items = [s for s in day2.slots if s.kind == "item"]
    assert len(day2_items) == 1
    assert day2_items[0].item is not None and day2_items[0].item.id == "late-deploy"
    assert (day2_items[0].start_time, day2_items[0].end_time, day2_items[0].duration_minutes) == (
        "00:00",
        "01:30",
        90,
    )


def test_build_day_schedule_dst_spring_forward_and_fall_back_elapsed_minutes() -> None:
    tz_name = "America/New_York"

    # Spring-forward: 2026-03-08 (02:00 jumps to 03:00; 00:00..06:00 is 5 elapsed hours = 300m)
    spring_item = _make_item(
        "spring-maint",
        title="Spring Maintenance",
        start_at="2026-03-08T01:00:00-05:00",
        end_at="2026-03-08T04:00:00-04:00",
    )
    spring_sched = build_day_schedule(
        date(2026, 3, 8),
        [spring_item],
        tz_name,
        work_start_hour=0,
        work_end_hour=6,
    )
    spring_items = [s for s in spring_sched.slots if s.kind == "item"]
    spring_free = [s for s in spring_sched.slots if s.kind == "free"]
    assert len(spring_items) == 1
    assert spring_items[0].duration_minutes == 120  # 01:00 EST -> 04:00 EDT = 2h elapsed
    assert [(s.start_time, s.end_time, s.duration_minutes) for s in spring_free] == [
        ("00:00", "01:00", 60),
        ("04:00", "06:00", 120),
    ]

    # Fall-back: 2026-11-01 (01:00 repeats; 00:00..05:00 is 6 elapsed hours = 360m)
    fall_item = _make_item(
        "fall-maint",
        title="Fall Maintenance",
        start_at="2026-11-01T00:30:00-04:00",
        end_at="2026-11-01T02:30:00-05:00",
    )
    fall_sched = build_day_schedule(
        date(2026, 11, 1),
        [fall_item],
        tz_name,
        work_start_hour=0,
        work_end_hour=5,
    )
    fall_items = [s for s in fall_sched.slots if s.kind == "item"]
    fall_free = [s for s in fall_sched.slots if s.kind == "free"]
    assert len(fall_items) == 1
    assert fall_items[0].duration_minutes == 180  # 00:30 EDT -> 02:30 EST = 3h elapsed
    assert [(s.start_time, s.end_time, s.duration_minutes) for s in fall_free] == [
        ("00:00", "00:30", 30),
        ("02:30", "05:00", 150),
    ]


def test_build_free_busy_week_merges_overlaps_excludes_cancelled_and_untimed_todos() -> None:
    week_start = date(2026, 12, 21)
    items = [
        # Overlapping + adjacent busy blocks on Mon Dec 21:
        # 09:00-10:00, 09:30-10:30, 10:30-11:00 -> merged 09:00-11:00 (120m)
        _make_item(
            "m1",
            title="M1",
            start_at="2026-12-21T09:00:00+00:00",
            end_at="2026-12-21T10:00:00+00:00",
        ),
        _make_item(
            "m2",
            title="M2",
            start_at="2026-12-21T09:30:00+00:00",
            end_at="2026-12-21T10:30:00+00:00",
        ),
        _make_item(
            "m3",
            title="M3",
            start_at="2026-12-21T10:30:00+00:00",
            end_at="2026-12-21T11:00:00+00:00",
        ),
        # Out-of-hours meetings on Mon Dec 21
        _make_item(
            "early",
            title="Early Sync",
            start_at="2026-12-21T06:30:00+00:00",
            end_at="2026-12-21T07:30:00+00:00",
        ),
        _make_item(
            "evening",
            title="Evening Sync",
            start_at="2026-12-21T20:30:00+00:00",
            end_at="2026-12-21T21:30:00+00:00",
        ),
        # Excluded: cancelled & canceled events, untimed due_at-only todo
        _make_item(
            "cancelled-1",
            title="Cancelled",
            start_at="2026-12-21T13:00:00+00:00",
            end_at="2026-12-21T14:00:00+00:00",
            status="cancelled",
        ),
        _make_item(
            "cancelled-2",
            title="Canceled",
            start_at="2026-12-21T14:00:00+00:00",
            end_at="2026-12-21T15:00:00+00:00",
            status="Canceled",
        ),
        _make_item(
            "untimed-todo",
            title="Submit report",
            kind="todo",
            start_at=None,
            end_at=None,
            due_at="2026-12-21T16:00:00+00:00",
        ),
        # Timed event with end_at=None on Tue Dec 22 -> defaults to 30m (14:00-14:30)
        _make_item(
            "no-end",
            title="Quick Chat",
            start_at="2026-12-22T14:00:00+00:00",
            end_at=None,
        ),
        # Timed event with end_at=None near midnight on Tue Dec 22 -> clamped to day end (15m)
        _make_item(
            "near-midnight-no-end",
            title="Midnight Check",
            start_at="2026-12-22T23:45:00+00:00",
            end_at=None,
        ),
        # Multi-day all-day busy event covering Wed Dec 23 and Thu Dec 24 (NOT Fri Dec 25)
        _make_item(
            "allday-conf",
            title="Conference",
            start_at="2026-12-23",
            end_at="2026-12-25",
            all_day=True,
        ),
        # Cancelled all-day event excluded
        _make_item(
            "allday-cancelled",
            title="Cancelled PTO",
            start_at="2026-12-25",
            end_at="2026-12-26",
            all_day=True,
            status="cancelled",
        ),
    ]

    summaries = build_free_busy_week(week_start, items, "UTC")
    assert len(summaries) == 7
    assert all(isinstance(s, FreeBusyDaySummary) for s in summaries)
    assert [s.day for s in summaries] == [
        date(2026, 12, 21),
        date(2026, 12, 22),
        date(2026, 12, 23),
        date(2026, 12, 24),
        date(2026, 12, 25),
        date(2026, 12, 26),
        date(2026, 12, 27),
    ]

    mon = summaries[0]
    assert len(mon.busy_intervals) == 3
    assert all(isinstance(b, BusyInterval) for b in mon.busy_intervals)
    assert [
        (b.start_dt.strftime("%H:%M"), b.end_dt.strftime("%H:%M"), b.out_of_hours, [i.id for i in b.items])
        for b in mon.busy_intervals
    ] == [
        ("06:30", "07:30", True, ["early"]),
        ("09:00", "11:00", False, ["m1", "m2", "m3"]),
        ("20:30", "21:30", True, ["evening"]),
    ]
    assert mon.total_busy_minutes == 240  # 60 + 120 + 60
    assert all(isinstance(f, FreeInterval) for f in mon.free_intervals)
    assert [
        (f.start_dt.strftime("%H:%M"), f.end_dt.strftime("%H:%M"), f.duration_minutes)
        for f in mon.free_intervals
    ] == [
        ("08:00", "09:00", 60),
        ("11:00", "20:00", 540),
    ]
    assert mon.total_free_minutes == 600

    tue = summaries[1]
    assert [
        (b.start_dt.strftime("%H:%M"), b.end_dt.strftime("%H:%M"), b.out_of_hours)
        for b in tue.busy_intervals
    ] == [
        ("14:00", "14:30", False),
        ("23:45", "00:00", True),
    ]
    assert tue.total_busy_minutes == 45  # 30m + 15m clamped to day end
    assert tue.total_free_minutes == 690  # 720 - 30

    wed, thu, fri = summaries[2], summaries[3], summaries[4]
    assert [it.id for it in wed.all_day_busy] == ["allday-conf"]
    assert [it.id for it in thu.all_day_busy] == ["allday-conf"]
    assert fri.all_day_busy == ()


def test_build_free_busy_week_dst_preserves_exact_utc_minutes() -> None:
    tz_name = "America/New_York"
    ny = ZoneInfo(tz_name)

    # Week containing DST spring-forward Sunday 2026-03-08 (Mon 2026-03-02 .. Sun 2026-03-08)
    spring_items = [
        _make_item(
            "spring-evt",
            title="Spring Cutover",
            start_at="2026-03-08T01:00:00-05:00",
            end_at="2026-03-08T04:00:00-04:00",
        )
    ]
    spring_week = build_free_busy_week(
        date(2026, 3, 2),
        spring_items,
        tz_name,
        work_start_hour=0,
        work_end_hour=6,
    )
    spring_sun = spring_week[-1]
    assert spring_sun.day == date(2026, 3, 8)
    assert spring_sun.total_busy_minutes == 120
    assert spring_sun.total_free_minutes == 180
    assert spring_sun.busy_intervals[0].start_dt == datetime(2026, 3, 8, 1, 0, tzinfo=ny)
    assert spring_sun.busy_intervals[0].end_dt == datetime(2026, 3, 8, 4, 0, tzinfo=ny)

    # Week containing DST fall-back Sunday 2026-11-01 (Mon 2026-10-26 .. Sun 2026-11-01)
    fall_items = [
        _make_item(
            "fall-evt",
            title="Fall Cutover",
            start_at="2026-11-01T00:30:00-04:00",
            end_at="2026-11-01T02:30:00-05:00",
        )
    ]
    fall_week = build_free_busy_week(
        date(2026, 10, 26),
        fall_items,
        tz_name,
        work_start_hour=0,
        work_end_hour=5,
    )
    fall_sun = fall_week[-1]
    assert fall_sun.day == date(2026, 11, 1)
    assert fall_sun.total_busy_minutes == 180
    assert fall_sun.total_free_minutes == 180


def test_build_month_grid_all_day_end_before_start_and_pre_grid_span() -> None:
    items = [
        # end_at < start_at -> treated as single day on start_at only
        _make_item(
            "allday-inverted",
            title="Inverted Range",
            start_at="2026-12-10",
            end_at="2026-12-08",
            all_day=True,
        ),
        # Starts before 2026-12 grid start (2026-11-30) and ends inside grid on 2026-12-03
        _make_item(
            "allday-pre-grid",
            title="Long Trip",
            start_at="2026-11-25",
            end_at="2026-12-03",
            all_day=True,
        ),
    ]
    weeks = build_month_grid(date(2026, 12, 10), items, "UTC", today=date(2026, 12, 10))
    cells_by_day = {cell.day: cell for week in weeks for cell in week}

    assert [it.id for it in cells_by_day[date(2026, 12, 10)].items] == ["allday-inverted"]
    assert cells_by_day[date(2026, 12, 9)].items == ()
    assert cells_by_day[date(2026, 12, 11)].items == ()

    # Covered on Nov 30, Dec 1, Dec 2 and NOT Dec 3
    for d in (date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2)):
        assert [it.id for it in cells_by_day[d].items] == ["allday-pre-grid"]
    assert cells_by_day[date(2026, 12, 3)].items == ()


def test_build_day_schedule_multiday_middle_overlaps_work_edges_and_default_duration() -> None:
    # 3-day timed event: middle day Dec 22 is clamped to 00:00-24:00 (1440m), zero free slots
    multiday = _make_item(
        "three-day",
        title="On-call Rotation",
        start_at="2026-12-21T10:00:00+00:00",
        end_at="2026-12-23T10:00:00+00:00",
    )
    mid_sched = build_day_schedule(date(2026, 12, 22), [multiday], "UTC")
    assert len(mid_sched.slots) == 1
    assert mid_sched.slots[0].kind == "item"
    assert (
        mid_sched.slots[0].start_time,
        mid_sched.slots[0].end_time,
        mid_sched.slots[0].duration_minutes,
    ) == ("00:00", "24:00", 1440)

    # Overlapping/staggered events, work-boundary straddlers (07:30-09:00, 19:30-21:00),
    # timed event with end_at=None (blocks 30m free gap without fabricating end_time),
    # and due_at-only timed todo (does NOT block free gaps).
    day_items = [
        _make_item(
            "early-straddle",
            title="Early Straddle",
            start_at="2026-12-24T07:30:00+00:00",
            end_at="2026-12-24T09:00:00+00:00",
        ),
        _make_item(
            "overlap-a",
            title="Overlap A",
            start_at="2026-12-24T10:00:00+00:00",
            end_at="2026-12-24T11:30:00+00:00",
        ),
        _make_item(
            "overlap-b",
            title="Overlap B",
            start_at="2026-12-24T10:30:00+00:00",
            end_at="2026-12-24T12:00:00+00:00",
        ),
        _make_item(
            "point-event",
            title="No-End Checkin",
            start_at="2026-12-24T14:00:00+00:00",
            end_at=None,
        ),
        _make_item(
            "due-only-todo",
            title="File Expense Report",
            kind="todo",
            start_at=None,
            end_at=None,
            due_at="2026-12-24T16:00:00+00:00",
        ),
        _make_item(
            "late-straddle",
            title="Late Straddle",
            start_at="2026-12-24T19:30:00+00:00",
            end_at="2026-12-24T21:00:00+00:00",
        ),
    ]
    sched = build_day_schedule(date(2026, 12, 24), day_items, "UTC")
    item_slots = {s.item.id: s for s in sched.slots if s.kind == "item" and s.item is not None}
    assert item_slots["point-event"].start_time == "14:00"
    assert item_slots["point-event"].end_time is None
    assert item_slots["point-event"].duration_minutes is None
    assert item_slots["due-only-todo"].start_time == "16:00"
    assert item_slots["due-only-todo"].end_time is None

    free_slots = [s for s in sched.slots if s.kind == "free"]
    # Work window 08:00-20:00 minus [08:00-09:00], [10:00-12:00], [14:00-14:30], [19:30-20:00]:
    # Free: 09:00-10:00 (60m), 12:00-14:00 (120m), 14:30-19:30 (300m; due-only todo at 16:00 does NOT block)
    assert [(s.start_time, s.end_time, s.duration_minutes) for s in free_slots] == [
        ("09:00", "10:00", 60),
        ("12:00", "14:00", 120),
        ("14:30", "19:30", 300),
    ]


def test_build_free_busy_week_straddling_work_boundaries_marks_out_of_hours_and_clips_free() -> None:
    week_start = date(2026, 12, 21)
    items = [
        _make_item(
            "straddle-morning",
            title="Morning Straddle",
            start_at="2026-12-21T07:30:00+00:00",
            end_at="2026-12-21T09:00:00+00:00",
        ),
        _make_item(
            "straddle-evening",
            title="Evening Straddle",
            start_at="2026-12-21T19:30:00+00:00",
            end_at="2026-12-21T21:00:00+00:00",
        ),
    ]
    summaries = build_free_busy_week(week_start, items, "UTC")
    mon = summaries[0]

    assert [
        (b.start_dt.strftime("%H:%M"), b.end_dt.strftime("%H:%M"), b.out_of_hours)
        for b in mon.busy_intervals
    ] == [
        ("07:30", "09:00", True),
        ("19:30", "21:00", True),
    ]
    assert mon.total_busy_minutes == 180  # 90m + 90m
    # Free within [08:00, 20:00] subtracts only the in-hours portions (08:00-09:00=60m, 19:30-20:00=30m)
    assert [
        (f.start_dt.strftime("%H:%M"), f.end_dt.strftime("%H:%M"), f.duration_minutes)
        for f in mon.free_intervals
    ] == [("09:00", "19:30", 630)]
    assert mon.total_free_minutes == 630  # 720 - 60 - 30
