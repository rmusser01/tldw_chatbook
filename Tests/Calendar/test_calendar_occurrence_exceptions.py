"""TDD tests for recurrence serialization/splitting, occurrence exceptions, and scope capability gating."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from tldw_chatbook.Calendar_Interop.calendar_scope_service import (
    CalendarBackend,
    CalendarScopeService,
)
from tldw_chatbook.Calendar_Interop.constants import CALENDAR_SOURCE_OWNER_PROVIDER
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarError,
    CalendarReadOnlyError,
    CalendarValidationError,
)
from tldw_chatbook.Calendar_Interop.local_calendar_db import (
    SCHEMA_VERSION,
    LocalCalendarDB,
)
from tldw_chatbook.Calendar_Interop.local_calendar_service import LocalCalendarService
from tldw_chatbook.Calendar_Interop.recurrence import (
    LocalRecurrenceRule,
    count_rule_occurrences_before,
    expand_recurrence_set,
    partition_temporal_list,
    split_rrule_at,
)
from tldw_chatbook.runtime_policy.types import PolicyDecision, PolicyDeniedError
from tldw_chatbook.runtime_policy.unsupported_capabilities import (
    validate_unsupported_capability_report,
)
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarItemUpdateRequest,
    CalendarRecurrenceRequest,
)


class _RecordingPolicyEnforcer:
    def __init__(self, *, deny_actions: set[str] | None = None) -> None:
        self.calls: list[str] = []
        self.deny_actions = set(deny_actions or set())

    def require_ui_action_allowed(self, *, action_id: str) -> PolicyDecision:
        self.calls.append(action_id)
        if action_id in self.deny_actions:
            return PolicyDecision(
                allowed=False,
                reason_code="authority_denied",
                user_message=f"Denied {action_id}",
                effective_source="local",
                authority_owner="local",
            )
        return PolicyDecision(
            allowed=True,
            reason_code=None,
            user_message="",
            effective_source="local",
            authority_owner="local",
        )


# ---------------------------------------------------------------------------
# 1. LocalRecurrenceRule.to_rrule()
# ---------------------------------------------------------------------------


def test_to_rrule_canonical_formatting_and_strict_roundtrip():
    rules_and_expected = [
        (
            LocalRecurrenceRule(freq="DAILY"),
            "FREQ=DAILY",
        ),
        (
            LocalRecurrenceRule(freq="DAILY", interval=3, count=5),
            "FREQ=DAILY;INTERVAL=3;COUNT=5",
        ),
        (
            LocalRecurrenceRule(
                freq="WEEKLY",
                interval=2,
                byday=("MO", "WE", "FR"),
                wkst="MO",
                until=date(2026, 12, 31),
            ),
            "FREQ=WEEKLY;INTERVAL=2;BYDAY=MO,WE,FR;UNTIL=2026-12-31",
        ),
        (
            LocalRecurrenceRule(
                freq="WEEKLY",
                byday=("SU", "TU"),
                wkst="SU",
                until=datetime(2026, 12, 20, 12, 0, 0, tzinfo=ZoneInfo("America/New_York")),
            ),
            "FREQ=WEEKLY;BYDAY=SU,TU;WKST=SU;UNTIL=2026-12-20T17:00:00+00:00",
        ),
        (
            LocalRecurrenceRule(
                freq="MONTHLY",
                interval=2,
                until=datetime(2027, 3, 15, 9, 30, 0),  # naive treated as UTC
            ),
            "FREQ=MONTHLY;INTERVAL=2;UNTIL=2027-03-15T09:30:00+00:00",
        ),
    ]
    for rule, expected in rules_and_expected:
        serialized = rule.to_rrule()
        assert serialized == expected
        reparsed = LocalRecurrenceRule.from_rrule(serialized, strict=True)
        assert reparsed.freq == rule.freq
        assert reparsed.interval == rule.interval
        assert reparsed.byday == rule.byday
        assert reparsed.wkst == rule.wkst
        assert reparsed.count == rule.count
        if isinstance(rule.until, datetime):
            expected_utc = (
                rule.until.astimezone(timezone.utc)
                if rule.until.tzinfo is not None
                else rule.until.replace(tzinfo=timezone.utc)
            )
            assert reparsed.until == expected_utc
        else:
            assert reparsed.until == rule.until


def test_to_rrule_rejects_complex_clauses_and_count_plus_until():
    complex_rule = LocalRecurrenceRule.from_rrule(
        "FREQ=MONTHLY;BYDAY=2MO;BYSETPOS=1", strict=False
    )
    with pytest.raises(CalendarValidationError):
        complex_rule.to_rrule()

    both_rule = LocalRecurrenceRule(
        freq="DAILY", count=5, until=date(2026, 12, 31)
    )
    with pytest.raises(CalendarValidationError):
        both_rule.to_rrule()


# ---------------------------------------------------------------------------
# 2. count_rule_occurrences_before, split_rrule_at, partition_temporal_list
# ---------------------------------------------------------------------------


def test_split_rrule_count_ignores_rdate_and_counts_exdate_accurately():
    # Daily COUNT=5 starting Mon Dec 7: Dec 7, 8, 9, 10, 11.
    # Even if Dec 8 is in EXDATE and Dec 7T15:00 is in RDATE, splitting at Dec 9
    # means 2 rule occurrences (Dec 7, Dec 8) occurred strictly before Dec 9,
    # leaving COUNT=3 (Dec 9, 10, 11) for the child series.
    tz = timezone.utc
    rule = LocalRecurrenceRule.from_rrule("FREQ=DAILY;COUNT=5", strict=True)
    anchor = datetime(2026, 12, 7, 9, 0, tzinfo=tz)
    split = datetime(2026, 12, 9, 9, 0, tzinfo=tz)

    consumed = count_rule_occurrences_before(
        rule, anchor_start=anchor, split_start=split, all_day=False, tz=tz, civil_tz=tz
    )
    assert consumed == 2

    parent_rule, child_rule = split_rrule_at(
        rule, anchor_start=anchor, split_start=split, all_day=False, tz=tz, civil_tz=tz
    )
    assert parent_rule is not None
    assert parent_rule.count is None
    assert parent_rule.until == datetime(2026, 12, 9, 8, 59, 59, tzinfo=timezone.utc)
    assert child_rule.count == 3
    assert child_rule.until is None


def test_split_rrule_until_preserves_child_until_and_truncates_parent():
    tz = timezone.utc
    rule = LocalRecurrenceRule.from_rrule(
        "FREQ=WEEKLY;BYDAY=MO,WE;UNTIL=2026-12-30T23:59:59+00:00", strict=True
    )
    anchor = datetime(2026, 12, 7, 9, 0, tzinfo=tz)
    split = datetime(2026, 12, 16, 9, 0, tzinfo=tz)

    parent_rule, child_rule = split_rrule_at(
        rule, anchor_start=anchor, split_start=split, all_day=False, tz=tz, civil_tz=tz
    )
    assert parent_rule is not None
    assert parent_rule.until == datetime(2026, 12, 16, 8, 59, 59, tzinfo=timezone.utc)
    assert parent_rule.count is None
    assert child_rule.until == datetime(2026, 12, 30, 23, 59, 59, tzinfo=timezone.utc)
    assert child_rule.byday == ("MO", "WE")


def test_split_rrule_at_or_before_anchor_returns_none_parent():
    tz = timezone.utc
    rule = LocalRecurrenceRule.from_rrule("FREQ=DAILY;COUNT=4", strict=True)

    parent_eq, child_eq = split_rrule_at(
        rule,
        anchor_start=datetime(2026, 12, 7, 9, 0, tzinfo=tz),
        split_start=datetime(2026, 12, 7, 9, 0, tzinfo=tz),
        all_day=False,
        tz=tz,
        civil_tz=tz,
    )
    assert parent_eq is None
    assert child_eq == rule

    parent_before, child_before = split_rrule_at(
        rule,
        anchor_start=date(2026, 12, 7),
        split_start=date(2026, 12, 6),
        all_day=True,
        tz=tz,
        civil_tz=tz,
    )
    assert parent_before is None
    assert child_before == rule


@pytest.mark.parametrize(
    ("anchor_str", "split_str", "win_start", "win_end"),
    [
        # DST spring-forward in America/New_York: 2026-03-08 (EST -05:00 -> EDT -04:00)
        (
            "2026-03-06T09:00:00-05:00",
            "2026-03-09T09:00:00-04:00",
            "2026-03-06T00:00:00-05:00",
            "2026-03-13T00:00:00-04:00",
        ),
        # DST fall-back in America/New_York: 2026-11-01 (EDT -04:00 -> EST -05:00)
        (
            "2026-10-30T09:00:00-04:00",
            "2026-11-02T09:00:00-05:00",
            "2026-10-30T00:00:00-04:00",
            "2026-11-06T00:00:00-05:00",
        ),
    ],
)
def test_split_rrule_dst_transitions_have_exact_cutoffs(
    anchor_str: str, split_str: str, win_start: str, win_end: str
):
    ny = ZoneInfo("America/New_York")
    rule = LocalRecurrenceRule.from_rrule("FREQ=DAILY;COUNT=6", strict=True)
    parent_rule, child_rule = split_rrule_at(
        rule,
        anchor_start=anchor_str,
        split_start=split_str,
        all_day=False,
        tz=ny,
        civil_tz=ny,
    )
    assert parent_rule is not None
    assert child_rule.count == 3

    orig = expand_recurrence_set(
        item_start=anchor_str,
        item_end=None,
        all_day=False,
        timezone_name="America/New_York",
        rrule=rule.to_rrule(),
        rdate=None,
        exdate=None,
        window_start=win_start,
        window_end=win_end,
    )
    parent_exp = expand_recurrence_set(
        item_start=anchor_str,
        item_end=None,
        all_day=False,
        timezone_name="America/New_York",
        rrule=parent_rule.to_rrule(),
        rdate=None,
        exdate=None,
        window_start=win_start,
        window_end=win_end,
    )
    child_exp = expand_recurrence_set(
        item_start=split_str,
        item_end=None,
        all_day=False,
        timezone_name="America/New_York",
        rrule=child_rule.to_rrule(),
        rdate=None,
        exdate=None,
        window_start=win_start,
        window_end=win_end,
    )
    orig_starts = [o.start_at.isoformat() for o in orig.occurrences]
    combined = [o.start_at.isoformat() for o in parent_exp.occurrences] + [
        o.start_at.isoformat() for o in child_exp.occurrences
    ]
    assert len(parent_exp.occurrences) == 3
    assert len(child_exp.occurrences) == 3
    assert combined == orig_starts


def test_split_rrule_all_day_and_complex_clauses_and_monthly_clamping():
    ny = ZoneInfo("America/New_York")
    all_day_rule = LocalRecurrenceRule.from_rrule("FREQ=WEEKLY;COUNT=4", strict=True)
    parent_rule, child_rule = split_rrule_at(
        all_day_rule,
        anchor_start=date(2026, 12, 1),
        split_start=date(2026, 12, 15),
        all_day=True,
        tz=ny,
        civil_tz=ny,
    )
    assert parent_rule is not None
    assert parent_rule.until == date(2026, 12, 14)
    assert parent_rule.to_rrule() == "FREQ=WEEKLY;UNTIL=2026-12-14"
    assert child_rule.count == 2

    monthly = LocalRecurrenceRule.from_rrule("FREQ=MONTHLY;COUNT=5", strict=True)
    m_parent, m_child = split_rrule_at(
        monthly,
        anchor_start=date(2026, 1, 31),
        split_start=date(2026, 3, 31),
        all_day=True,
        tz=timezone.utc,
        civil_tz=timezone.utc,
    )
    assert m_parent is not None
    assert m_parent.until == date(2026, 3, 30)
    assert m_child.count == 3  # Jan 31 and Feb 28 consumed

    complex_rule = LocalRecurrenceRule.from_rrule(
        "FREQ=MONTHLY;BYDAY=1MO;BYSETPOS=1", strict=False
    )
    with pytest.raises(CalendarValidationError):
        split_rrule_at(
            complex_rule,
            anchor_start=date(2026, 12, 7),
            split_start=date(2027, 1, 4),
            all_day=True,
            tz=timezone.utc,
            civil_tz=timezone.utc,
        )


def test_partition_temporal_list_all_day_and_timed():
    tz = ZoneInfo("America/New_York")
    before, after = partition_temporal_list(
        [
            "2026-12-08T09:00:00-05:00",
            "2026-12-10T14:00:00+00:00",  # == 2026-12-10T09:00:00-05:00
            "2026-12-12T09:00:00-05:00",
        ],
        split_start="2026-12-10T09:00:00-05:00",
        all_day=False,
        tz=tz,
        civil_tz=tz,
        exclude_equal_from_after=True,
    )
    assert before == ["2026-12-08T09:00:00-05:00"]
    assert after == ["2026-12-12T09:00:00-05:00"]

    before_inc, after_inc = partition_temporal_list(
        ["2026-12-08", "2026-12-10", "2026-12-12"],
        split_start=date(2026, 12, 10),
        all_day=True,
        tz=tz,
        civil_tz=tz,
        exclude_equal_from_after=False,
    )
    assert before_inc == ["2026-12-08"]
    assert after_inc == ["2026-12-10", "2026-12-12"]


# ---------------------------------------------------------------------------
# 3. LocalCalendarDB atomic helpers & SCHEMA_VERSION invariant
# ---------------------------------------------------------------------------


def test_db_schema_version_stays_2_and_in_tx_helpers_work():
    assert SCHEMA_VERSION == 2
    db = LocalCalendarDB(Path(":memory:"))
    try:
        cal = db.create_calendar(name="Personal", timezone="UTC")
        t1 = "2026-12-01T00:00:00+00:00"
        t2 = "2026-12-02T00:00:00+00:00"
        with db.transaction() as conn:
            created = db.create_item_in_tx(
                conn,
                calendar_id=cal.id,
                kind="event",
                title="Atomic Event",
                start_at="2026-12-07T09:00:00+00:00",
                end_at="2026-12-07T10:00:00+00:00",
                timestamp=t1,
            )
            assert created.created_at == t1
            assert created.updated_at == t1
            touched = db.touch_item_updated_at_in_tx(conn, created.id, timestamp=t2)
            assert touched.updated_at == t2
            assert touched.created_at == t1

        reloaded = db.get_item(created.id)
        assert reloaded.updated_at == t2
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. LocalCalendarService.cancel_occurrence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_occurrence_timed_idempotent_and_rdate_cleanup():
    policy = _RecordingPolicyEnforcer()
    svc = LocalCalendarService(Path(":memory:"), policy_enforcer=policy)
    try:
        cal = await svc.create_calendar({"name": "Work", "timezone": "America/New_York"})
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Standup",
                "start_at": "2026-12-07T09:00:00-05:00",
                "end_at": "2026-12-07T09:30:00-05:00",
                "timezone": "America/New_York",
                "recurrence": {
                    "rrule": "FREQ=DAILY;COUNT=4",
                    "rdate": ["2026-12-12T09:00:00-05:00"],
                },
            }
        )
        orig_updated = master.updated_at

        # Cancel regular occurrence #2 (2026-12-08)
        updated = await svc.cancel_occurrence(master.id, "2026-12-08T09:00:00-05:00")
        assert "calendar.items.update.local" in policy.calls
        assert updated.recurrence is not None
        assert updated.recurrence.exdate == ["2026-12-08T14:00:00+00:00"]
        assert updated.updated_at >= orig_updated

        # Idempotent on repeated cancellation (equivalent instant in UTC)
        updated_again = await svc.cancel_occurrence(master.id, "2026-12-08T14:00:00+00:00")
        assert updated_again.recurrence is not None
        assert updated_again.recurrence.exdate == ["2026-12-08T14:00:00+00:00"]

        # Cancel RDATE occurrence -> removed from rdate AND added to exdate
        updated_rdate = await svc.cancel_occurrence(master.id, "2026-12-12T09:00:00-05:00")
        assert updated_rdate.recurrence is not None
        assert updated_rdate.recurrence.rdate is None or updated_rdate.recurrence.rdate == []
        assert "2026-12-12T14:00:00+00:00" in (updated_rdate.recurrence.exdate or [])

        agenda = await svc.get_agenda(
            "2026-12-07T00:00:00-05:00",
            "2026-12-15T00:00:00-05:00",
            include_scheduled_tasks=False,
        )
        starts = [item.start_at for item in agenda.items]
        assert starts == [
            "2026-12-07T09:00:00-05:00",
            "2026-12-09T09:00:00-05:00",
            "2026-12-10T09:00:00-05:00",
        ]
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_cancel_occurrence_all_day_and_rejects_non_recurring_or_provider():
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Personal", "timezone": "UTC"})
        all_day_master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "All Day Sync",
                "start_at": "2026-12-07",
                "end_at": "2026-12-08",
                "all_day": True,
                "recurrence": {"rrule": "FREQ=DAILY;COUNT=3"},
            }
        )
        res = await svc.cancel_occurrence(all_day_master.id, "2026-12-08")
        assert res.recurrence is not None
        assert res.recurrence.exdate == ["2026-12-08"]

        single = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "One-off",
                "start_at": "2026-12-07T10:00:00+00:00",
            }
        )
        with pytest.raises(CalendarValidationError):
            await svc.cancel_occurrence(single.id, "2026-12-07T10:00:00+00:00")

        provider_row = svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Remote Series",
            start_at="2026-12-07T11:00:00+00:00",
            source_owner=CALENDAR_SOURCE_OWNER_PROVIDER,
            provider_owned=True,
            recurrence={"rrule": "FREQ=DAILY;COUNT=3"},
        )
        with pytest.raises(CalendarReadOnlyError):
            await svc.cancel_occurrence(provider_row.id, "2026-12-08T11:00:00+00:00")
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# 5. LocalCalendarService.edit_occurrence_single
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_edit_occurrence_single_sparse_patch_duration_tags_and_agenda():
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Work", "timezone": "America/New_York"})
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Team Sync",
                "start_at": "2026-12-07T09:00:00-05:00",
                "end_at": "2026-12-07T10:00:00-05:00",
                "timezone": "America/New_York",
                "local_tags": ["team"],
                "metadata": {
                    "custom": "keep",
                    "item_start_at": "stale-view-key",
                    "item_due_at": "stale-due-key",
                },
                "recurrence": {"rrule": "FREQ=DAILY;COUNT=3"},
            }
        )
        # Add actor tag overlay directly so we test merged base+overlay tags
        svc.db.set_actor_local_tags(master.id, author_user_id=1, tags=["focus"])

        # Sparse title-only patch on occurrence #2 anchors on 2026-12-08 (+1h duration)
        detached = await svc.edit_occurrence_single(
            master.id,
            "2026-12-08T09:00:00-05:00",
            {"title": "Team Sync (Special Guest)"},
        )
        assert detached.id != master.id
        assert detached.recurrence is None
        assert detached.copied_from_item_id == master.id
        assert detached.title == "Team Sync (Special Guest)"
        assert detached.start_at == "2026-12-08T09:00:00-05:00"
        assert detached.end_at == "2026-12-08T10:00:00-05:00"
        assert detached.local_tags == ["team", "focus"]
        assert detached.metadata["custom"] == "keep"
        assert "item_start_at" not in detached.metadata
        assert "item_due_at" not in detached.metadata
        assert detached.metadata["recurrence_exception_of"] == master.id
        assert detached.metadata["recurrence_original_start"] == "2026-12-08T14:00:00+00:00"

        # Master now excludes 2026-12-08
        reloaded_master = await svc.get_item(master.id)
        assert reloaded_master.recurrence is not None
        assert reloaded_master.recurrence.exdate == ["2026-12-08T14:00:00+00:00"]

        # Moving start_at without end_at on occurrence #3 auto-shifts end_at by master duration (1h)
        moved = await svc.edit_occurrence_single(
            master.id,
            "2026-12-09T09:00:00-05:00",
            {"start_at": "2026-12-09T11:30:00-05:00"},
        )
        assert moved.start_at == "2026-12-09T11:30:00-05:00"
        assert moved.end_at == "2026-12-09T12:30:00-05:00"

        agenda = await svc.get_agenda(
            "2026-12-07T00:00:00-05:00",
            "2026-12-11T00:00:00-05:00",
            include_scheduled_tasks=False,
        )
        assert [(i.title, i.start_at, i.end_at) for i in agenda.items] == [
            ("Team Sync", "2026-12-07T09:00:00-05:00", "2026-12-07T10:00:00-05:00"),
            ("Team Sync (Special Guest)", "2026-12-08T09:00:00-05:00", "2026-12-08T10:00:00-05:00"),
            ("Team Sync", "2026-12-09T11:30:00-05:00", "2026-12-09T12:30:00-05:00"),
        ]
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_edit_occurrence_single_due_only_todo_and_atomic_rollback():
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Tasks", "timezone": "UTC"})
        todo = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "todo",
                "title": "Submit report",
                "due_at": "2026-12-07T17:00:00+00:00",
                "recurrence": {"rrule": "FREQ=WEEKLY;COUNT=3"},
            }
        )
        detached_todo = await svc.edit_occurrence_single(
            todo.id,
            "2026-12-14T17:00:00+00:00",
            {"title": "Submit Q4 report"},
        )
        assert detached_todo.kind == "todo"
        assert detached_todo.start_at is None
        assert detached_todo.end_at is None
        assert detached_todo.due_at == "2026-12-14T17:00:00+00:00"
        assert detached_todo.recurrence is None

        # Atomicity: validation error rolls back master exdate cleanly
        event = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Review",
                "start_at": "2026-12-07T10:00:00+00:00",
                "end_at": "2026-12-07T11:00:00+00:00",
                "recurrence": {"rrule": "FREQ=DAILY;COUNT=3"},
            }
        )
        with pytest.raises(CalendarValidationError):
            await svc.edit_occurrence_single(
                event.id,
                "2026-12-08T10:00:00+00:00",
                {
                    "start_at": "2026-12-08T12:00:00+00:00",
                    "end_at": "2026-12-08T11:00:00+00:00",
                },
            )
        reloaded = await svc.get_item(event.id)
        assert reloaded.recurrence is not None
        assert reloaded.recurrence.exdate is None
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# 6. LocalCalendarService.edit_occurrence_following
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_edit_occurrence_following_splits_count_and_partitions_exdate_rdate():
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Work", "timezone": "UTC"})
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Daily Check-in",
                "start_at": "2026-12-07T09:00:00+00:00",
                "end_at": "2026-12-07T09:30:00+00:00",
                "local_tags": ["daily"],
                "recurrence": {
                    "rrule": "FREQ=DAILY;COUNT=5",  # Dec 7, 8, 9, 10, 11
                    "exdate": [
                        "2026-12-08T09:00:00+00:00",  # before split -> stays on master
                        "2026-12-09T09:00:00+00:00",  # equal to split -> dropped from child
                        "2026-12-10T09:00:00+00:00",  # after split -> moves to child
                    ],
                    "rdate": [
                        "2026-12-07T15:00:00+00:00",  # before split -> stays on master
                        "2026-12-12T15:00:00+00:00",  # after split -> moves to child
                    ],
                },
            }
        )

        child = await svc.edit_occurrence_following(
            master.id,
            "2026-12-09T09:00:00+00:00",
            {
                "title": "Daily Check-in v2",
                "start_at": "2026-12-09T10:00:00+00:00",
            },
        )
        assert child.id != master.id
        assert child.copied_from_item_id == master.id
        assert child.metadata["recurrence_split_from"] == master.id
        assert child.metadata["recurrence_split_at"] == "2026-12-09T09:00:00+00:00"
        assert child.start_at == "2026-12-09T10:00:00+00:00"
        assert child.end_at == "2026-12-09T10:30:00+00:00"  # shifted by master's 30m duration
        assert child.recurrence is not None
        assert child.recurrence.rrule == "FREQ=DAILY;COUNT=3"
        assert child.recurrence.exdate == ["2026-12-10T09:00:00+00:00"]
        assert child.recurrence.rdate == ["2026-12-12T15:00:00+00:00"]

        reloaded_master = await svc.get_item(master.id)
        assert reloaded_master.recurrence is not None
        assert reloaded_master.recurrence.rrule == "FREQ=DAILY;UNTIL=2026-12-09T08:59:59+00:00"
        assert reloaded_master.recurrence.exdate == ["2026-12-08T09:00:00+00:00"]
        assert reloaded_master.recurrence.rdate == ["2026-12-07T15:00:00+00:00"]
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_edit_occurrence_following_weekly_byday_weekday_substitution():
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Work", "timezone": "UTC"})
        # Mon Dec 7 & Wed Dec 9, then Mon Dec 14 & Wed Dec 16
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Design Sync",
                "start_at": "2026-12-07T09:00:00+00:00",  # Monday
                "end_at": "2026-12-07T10:00:00+00:00",
                "recurrence": {"rrule": "FREQ=WEEKLY;BYDAY=MO,WE;COUNT=4"},
            }
        )
        # Move Wed Dec 9 occurrence to Thu Dec 10 without passing custom RRULE
        child = await svc.edit_occurrence_following(
            master.id,
            "2026-12-09T09:00:00+00:00",
            {
                "title": "Design Sync (Moved)",
                "start_at": "2026-12-10T09:00:00+00:00",  # Thursday
            },
        )
        assert child.recurrence is not None
        assert child.recurrence.rrule is not None
        child_rule = LocalRecurrenceRule.from_rrule(child.recurrence.rrule, strict=True)
        assert "TH" in child_rule.byday
        assert "WE" not in child_rule.byday
        assert "MO" in child_rule.byday

        agenda = await svc.get_agenda(
            "2026-12-07T00:00:00+00:00",
            "2026-12-20T00:00:00+00:00",
            include_scheduled_tasks=False,
        )
        starts_by_title = [(i.title, i.start_at) for i in agenda.items]
        assert ("Design Sync (Moved)", "2026-12-10T09:00:00+00:00") in starts_by_title
        assert ("Design Sync", "2026-12-07T09:00:00+00:00") in starts_by_title
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_edit_occurrence_following_at_anchor_updates_in_place_and_rejects_rdate_only():
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Work", "timezone": "UTC"})
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Original",
                "start_at": "2026-12-07T09:00:00+00:00",
                "end_at": "2026-12-07T10:00:00+00:00",
                "recurrence": {"rrule": "FREQ=DAILY;COUNT=4"},
            }
        )
        # Splitting at anchor updates master in place without creating a second item
        updated = await svc.edit_occurrence_following(
            master.id,
            "2026-12-07T09:00:00+00:00",
            {
                "title": "Updated Whole Series",
                "recurrence": CalendarRecurrenceRequest(rrule="FREQ=DAILY;COUNT=6"),
            },
        )
        assert updated.id == master.id
        assert updated.title == "Updated Whole Series"
        assert updated.recurrence is not None
        assert updated.recurrence.rrule == "FREQ=DAILY;COUNT=6"
        items_in_db = svc.db.list_items_in_window(
            [cal.id], "2026-12-01T00:00:00+00:00", "2026-12-30T00:00:00+00:00"
        )
        assert [i.id for i in items_in_db] == [master.id]

        # RDATE-only recurrence cannot be split
        rdate_only = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Ad-hoc Dates",
                "start_at": "2026-12-07T14:00:00+00:00",
                "recurrence": {"rdate": ["2026-12-10T14:00:00+00:00"]},
            }
        )
        with pytest.raises(CalendarValidationError):
            await svc.edit_occurrence_following(
                rdate_only.id,
                "2026-12-10T14:00:00+00:00",
                {"title": "Cannot Split"},
            )

        # Validation error rolls back master RRULE truncation cleanly
        with pytest.raises(CalendarValidationError):
            await svc.edit_occurrence_following(
                master.id,
                "2026-12-09T09:00:00+00:00",
                {
                    "start_at": "2026-12-09T12:00:00+00:00",
                    "end_at": "2026-12-09T11:00:00+00:00",
                },
            )
        still_master = await svc.get_item(master.id)
        assert still_master.recurrence is not None
        assert still_master.recurrence.rrule == "FREQ=DAILY;COUNT=6"
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# 7. CalendarScopeService capability gating & routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scope_service_occurrence_exception_capabilities_and_routing():
    policy = _RecordingPolicyEnforcer()
    local_svc = LocalCalendarService(Path(":memory:"))
    dummy_server = SimpleNamespace()
    scope = CalendarScopeService(
        local_service=local_svc,
        server_service=dummy_server,
        policy_enforcer=policy,
    )
    try:
        # Backwards compatibility: get_capabilities(mode="server") stays [] when healthy!
        assert scope.get_capabilities(mode=CalendarBackend.SERVER) == []

        assert scope.supports_occurrence_exceptions(mode=CalendarBackend.LOCAL) is True
        assert scope.supports_occurrence_exceptions(mode=CalendarBackend.SERVER) is False

        server_cap = scope.occurrence_exception_capability(mode=CalendarBackend.SERVER)
        assert server_cap["supported"] is False
        assert server_cap["reason_code"] == "capability_missing"
        assert server_cap["source"] == "server"
        assert server_cap["operation_id"] == "calendar.occurrences.exceptions.server"
        assert validate_unsupported_capability_report([server_cap])

        local_cap = scope.occurrence_exception_capability(mode=CalendarBackend.LOCAL)
        assert local_cap["supported"] is True
        assert local_cap["source"] == "local"

        # Local delegation works and enforces calendar.items.update.local
        cal = await local_svc.create_calendar({"name": "Local", "timezone": "UTC"})
        master = await local_svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Weekly",
                "start_at": "2026-12-07T09:00:00+00:00",
                "end_at": "2026-12-07T10:00:00+00:00",
                "recurrence": {"rrule": "FREQ=WEEKLY;COUNT=4"},
            }
        )

        cancelled = await scope.cancel_occurrence(
            master.id, "2026-12-14T09:00:00+00:00", mode="local"
        )
        assert cancelled.recurrence is not None
        assert "2026-12-14T09:00:00+00:00" in (cancelled.recurrence.exdate or [])

        single = await scope.edit_occurrence_single(
            master.id,
            "2026-12-21T09:00:00+00:00",
            CalendarItemUpdateRequest(title="Detached"),
            mode="local",
        )
        assert single.title == "Detached"

        following = await scope.edit_occurrence_following(
            master.id,
            "2026-12-28T09:00:00+00:00",
            CalendarItemUpdateRequest(title="Split"),
            mode="local",
        )
        assert following.title == "Split"
        assert policy.calls.count("calendar.items.update.local") == 3

        # Server mode refuses cleanly with CalendarError after policy check
        for method_call in (
            scope.cancel_occurrence(master.id, "2026-12-14T09:00:00+00:00", mode="server"),
            scope.edit_occurrence_single(
                master.id, "2026-12-14T09:00:00+00:00", {"title": "X"}, mode="server"
            ),
            scope.edit_occurrence_following(
                master.id, "2026-12-14T09:00:00+00:00", {"title": "X"}, mode="server"
            ),
        ):
            with pytest.raises(CalendarError):
                await method_call
        assert policy.calls.count("calendar.items.update.server") == 3

        # Policy denial stops execution before backend call
        denied_policy = _RecordingPolicyEnforcer(
            deny_actions={"calendar.items.update.local", "calendar.items.update.server"}
        )
        denied_scope = CalendarScopeService(
            local_service=local_svc,
            server_service=dummy_server,
            policy_enforcer=denied_policy,
        )
        with pytest.raises(PolicyDeniedError):
            await denied_scope.cancel_occurrence(
                master.id, "2026-12-14T09:00:00+00:00", mode="local"
            )
        with pytest.raises(PolicyDeniedError):
            await denied_scope.edit_occurrence_single(
                master.id, "2026-12-14T09:00:00+00:00", {"title": "X"}, mode="server"
            )

        # Missing local_service reports occurrence exceptions unsupported
        no_local_scope = CalendarScopeService(local_service=None, server_service=dummy_server)
        assert no_local_scope.supports_occurrence_exceptions(mode="local") is False
        no_local_cap = no_local_scope.occurrence_exception_capability(mode="local")
        assert no_local_cap["supported"] is False
        assert no_local_cap["reason_code"] == "capability_missing"
    finally:
        local_svc.close()


@pytest.mark.asyncio
async def test_edit_occurrence_single_all_day_multiday_and_following_due_only_todo_and_complex_rrule():
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Personal", "timezone": "UTC"})

        # Multi-day all-day event (3 days: Dec 7..Dec 10 half-open)
        all_day_master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Offsite",
                "start_at": "2026-12-07",
                "end_at": "2026-12-10",
                "all_day": True,
                "recurrence": {"rrule": "FREQ=WEEKLY;COUNT=3"},
            }
        )
        detached_all_day = await svc.edit_occurrence_single(
            all_day_master.id,
            "2026-12-14",
            {"title": "Offsite Week 2", "start_at": "2026-12-15"},
        )
        assert detached_all_day.all_day is True
        assert detached_all_day.start_at == "2026-12-15"
        assert detached_all_day.end_at == "2026-12-18"  # preserved 3-day civil span
        reloaded_ad = await svc.get_item(all_day_master.id)
        assert reloaded_ad.recurrence is not None
        assert reloaded_ad.recurrence.exdate == ["2026-12-14"]

        # Recurring due_at-only todo split preserves start_at=None
        todo_master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "todo",
                "title": "Pay invoice",
                "due_at": "2026-12-07T17:00:00+00:00",
                "recurrence": {"rrule": "FREQ=WEEKLY;COUNT=4"},
            }
        )
        todo_child = await svc.edit_occurrence_following(
            todo_master.id,
            "2026-12-21T17:00:00+00:00",
            {"title": "Pay updated invoice"},
        )
        assert todo_child.start_at is None
        assert todo_child.end_at is None
        assert todo_child.due_at == "2026-12-21T17:00:00+00:00"
        assert todo_child.recurrence is not None
        assert todo_child.recurrence.rrule == "FREQ=WEEKLY;COUNT=2"

        # Complex RRULE stored in DB fails closed on edit_occurrence_following
        complex_row = svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Complex Series",
            start_at="2026-12-07T09:00:00+00:00",
            end_at="2026-12-07T10:00:00+00:00",
            recurrence={"rrule": "FREQ=MONTHLY;BYDAY=1MO;BYSETPOS=1"},
        )
        with pytest.raises(CalendarValidationError):
            await svc.edit_occurrence_following(
                complex_row.id,
                "2027-01-04T09:00:00+00:00",
                {"title": "Should Fail"},
            )
    finally:
        svc.close()


def test_count_rule_occurrences_before_long_span_and_until_clamp():
    tz = timezone.utc
    # 5-year daily series with interval=2: verify O(1) seek matches exact math
    daily_rule = LocalRecurrenceRule.from_rrule("FREQ=DAILY;INTERVAL=2", strict=True)
    anchor = date(2020, 1, 1)
    split = date(2026, 12, 22)
    expected_daily = ((split - anchor).days - 1) // 2 + 1
    assert (
        count_rule_occurrences_before(
            daily_rule,
            anchor_start=anchor,
            split_start=split,
            all_day=True,
            tz=tz,
            civil_tz=tz,
        )
        == expected_daily
    )

    # Weekly with WKST=SU and BYDAY=MO,WE,FR over 3 years
    weekly_rule = LocalRecurrenceRule.from_rrule(
        "FREQ=WEEKLY;INTERVAL=2;WKST=SU;BYDAY=MO,WE,FR", strict=True
    )
    # Compare against explicit expansion over a 30-day window starting from anchor
    w_anchor = date(2026, 12, 9)  # Wednesday
    w_split = date(2027, 1, 6)  # Wednesday 4 weeks later
    # Week 0 (Sun Dec 6..Sat Dec 12): Wed Dec 9, Fri Dec 11 -> 2
    # Week 2 (Sun Dec 20..Sat Dec 26): Mon Dec 21, Wed Dec 23, Fri Dec 25 -> 3
    # Week 4 (Sun Jan 3..Sat Jan 9): Mon Jan 4 -> 1 (Wed Jan 6 is split_start, excluded)
    assert (
        count_rule_occurrences_before(
            weekly_rule,
            anchor_start=w_anchor,
            split_start=w_split,
            all_day=True,
            tz=tz,
            civil_tz=tz,
        )
        == 6
    )

    # Split after existing UNTIL does not extend parent's UNTIL past rule.until
    bounded_rule = LocalRecurrenceRule.from_rrule(
        "FREQ=DAILY;UNTIL=2026-12-05", strict=True
    )
    parent_rule, child_rule = split_rrule_at(
        bounded_rule,
        anchor_start=date(2026, 12, 1),
        split_start=date(2026, 12, 10),
        all_day=True,
        tz=tz,
        civil_tz=tz,
    )
    assert parent_rule is not None
    assert parent_rule.until == date(2026, 12, 5)
    assert child_rule.until == date(2026, 12, 5)


# ---------------------------------------------------------------------------
# 8. Reviewer Regression Tests (Findings #1-#5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_following_whole_series_fallback_shifts_end_byday_and_rec_timezone():
    """Finding #1: parent_rule is None shifts end_at, updates WEEKLY BYDAY, and syncs rec.timezone."""
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Work", "timezone": "America/New_York"})
        # Starts Mon Dec 7 09:00-10:00 EST with explicit rec.timezone and BYDAY=MO,WE
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Weekly Planning",
                "start_at": "2026-12-07T09:00:00-05:00",
                "end_at": "2026-12-07T10:00:00-05:00",
                "timezone": "America/New_York",
                "recurrence": {
                    "rrule": "FREQ=WEEKLY;BYDAY=MO,WE;COUNT=4",
                    "timezone": "America/New_York",
                },
            }
        )
        # Edit at anchor moving Monday -> Tuesday, changing timezone, omitting end_at & recurrence
        updated = await svc.edit_occurrence_following(
            master.id,
            "2026-12-07T09:00:00-05:00",
            {
                "start_at": "2026-12-08T09:00:00-08:00",
                "timezone": "America/Los_Angeles",
            },
        )
        assert updated.id == master.id
        assert updated.start_at == "2026-12-08T09:00:00-08:00"
        assert updated.end_at == "2026-12-08T10:00:00-08:00"
        assert updated.recurrence is not None
        assert updated.recurrence.timezone == "America/Los_Angeles"
        parsed = LocalRecurrenceRule.from_rrule(updated.recurrence.rrule or "", strict=True)
        assert parsed.byday == ("TU", "WE")

        # Also verify clearing start_at to None on a todo clears end_at cleanly
        todo = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "todo",
                "title": "Prep",
                "start_at": "2026-12-07T09:00:00+00:00",
                "end_at": "2026-12-07T10:00:00+00:00",
                "due_at": "2026-12-07T17:00:00+00:00",
                "recurrence": {"rrule": "FREQ=DAILY;COUNT=3"},
            }
        )
        cleared = await svc.edit_occurrence_following(
            todo.id,
            "2026-12-07T09:00:00+00:00",
            {"start_at": None},
        )
        assert cleared.id == todo.id
        assert cleared.start_at is None
        assert cleared.end_at is None
        assert cleared.due_at == "2026-12-07T17:00:00+00:00"
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_following_rdate_no_ghost_duplicate_and_rejects_trailing_rdate_past_until():
    """Finding #2: splitting on an RDATE drops it from child rdate and rejects RDATE > rule.until."""
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Work", "timezone": "UTC"})
        # Series with an RDATE inside its active span
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Daily Sync",
                "start_at": "2026-12-07T09:00:00+00:00",
                "end_at": "2026-12-07T09:30:00+00:00",
                "recurrence": {
                    "rrule": "FREQ=DAILY;COUNT=5",
                    "rdate": [
                        "2026-12-08T14:00:00+00:00",  # split target RDATE
                        "2026-12-10T14:00:00+00:00",  # future RDATE stays on child
                    ],
                },
            }
        )
        # Move the Dec 8 14:00 RDATE to 15:00 on split: old 14:00 must NOT remain in child.rdate
        child = await svc.edit_occurrence_following(
            master.id,
            "2026-12-08T14:00:00+00:00",
            {"start_at": "2026-12-08T15:00:00+00:00"},
        )
        assert child.recurrence is not None
        assert child.recurrence.rdate == ["2026-12-10T14:00:00+00:00"]

        # Trailing RDATE strictly after rule.until cannot be split
        bounded = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Bounded Series",
                "start_at": "2026-12-01T09:00:00+00:00",
                "end_at": "2026-12-01T10:00:00+00:00",
                "recurrence": {
                    "rrule": "FREQ=DAILY;UNTIL=2026-12-05T23:59:59+00:00",
                    "rdate": ["2026-12-10T09:00:00+00:00"],
                },
            }
        )
        with pytest.raises(CalendarValidationError):
            await svc.edit_occurrence_following(
                bounded.id,
                "2026-12-10T09:00:00+00:00",
                {"title": "Cannot split past UNTIL"},
            )
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_start_at_move_across_dst_preserves_post_dst_zoneinfo_offset():
    """Finding #3: moving start_at across DST boundary emits real post-DST offset (-04:00)."""
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "NY", "timezone": "America/New_York"})
        # 2-hour recurring event in America/New_York
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Night Maintenance",
                "start_at": "2026-03-07T01:30:00-05:00",
                "end_at": "2026-03-07T03:30:00-05:00",
                "timezone": "America/New_York",
                "recurrence": {"rrule": "FREQ=DAILY;COUNT=3"},
            }
        )
        # Move occurrence #2 to 2026-03-08 01:30 EST; 2h later crosses spring-forward -> 04:30 EDT (-04:00)
        detached = await svc.edit_occurrence_single(
            master.id,
            "2026-03-08T01:30:00-05:00",
            {"start_at": "2026-03-08T01:30:00-05:00"},
        )
        assert detached.start_at == "2026-03-08T01:30:00-05:00"
        assert detached.end_at == "2026-03-08T04:30:00-04:00"

        # Foreign explicit offset (+00:00) differing from America/New_York is preserved
        foreign = await svc.edit_occurrence_single(
            master.id,
            "2026-03-09T01:30:00-04:00",
            {"start_at": "2026-03-09T06:30:00+00:00"},
        )
        assert foreign.end_at == "2026-03-09T08:30:00+00:00"
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_following_timezone_update_syncs_child_rec_timezone_and_byday():
    """Finding #4: updating timezone in edit_occurrence_following updates child rec.timezone & BYDAY."""
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Global", "timezone": "UTC"})
        # Tue 23:00 UTC (in UTC it's Tuesday; in Asia/Tokyo it's Wed 08:00+09:00)
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Global Standup",
                "start_at": "2026-12-08T23:00:00+00:00",  # Tuesday UTC
                "end_at": "2026-12-08T23:30:00+00:00",
                "timezone": "UTC",
                "recurrence": {
                    "rrule": "FREQ=WEEKLY;BYDAY=TU;COUNT=4",
                    "timezone": "UTC",
                },
            }
        )
        # Split on occurrence #2 changing timezone to Asia/Tokyo (same instant is Wed in Tokyo)
        child = await svc.edit_occurrence_following(
            master.id,
            "2026-12-15T23:00:00+00:00",
            {"timezone": "Asia/Tokyo"},
        )
        assert child.timezone == "Asia/Tokyo"
        assert child.recurrence is not None
        assert child.recurrence.timezone == "Asia/Tokyo"
        child_rule = LocalRecurrenceRule.from_rrule(child.recurrence.rrule or "", strict=True)
        assert child_rule.byday == ("WE",)
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_all_day_toggle_emits_half_open_end_at_and_formats_due_at():
    """Finding #5: toggling timed -> all_day uses max(1, days) half-open end_at and formats due_at."""
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar({"name": "Tasks", "timezone": "UTC"})
        timed_todo = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "todo",
                "title": "Sprint Task",
                "start_at": "2026-12-07T09:00:00+00:00",
                "end_at": "2026-12-07T10:00:00+00:00",  # 1h (< 24h)
                "due_at": "2026-12-07T17:00:00+00:00",
                "recurrence": {"rrule": "FREQ=DAILY;COUNT=3"},
            }
        )
        # Toggle timed -> all_day without passing start_at/end_at/due_at
        detached_ad = await svc.edit_occurrence_single(
            timed_todo.id,
            "2026-12-08T09:00:00+00:00",
            {"all_day": True},
        )
        assert detached_ad.all_day is True
        assert detached_ad.start_at == "2026-12-08"
        assert detached_ad.end_at == "2026-12-09"  # canonical half-open [Dec 8, Dec 9)
        assert detached_ad.due_at == "2026-12-08"

        # Toggle timed -> all_day WITH explicit start_at (no end_at)
        detached_ad_moved = await svc.edit_occurrence_single(
            timed_todo.id,
            "2026-12-09T09:00:00+00:00",
            {"all_day": True, "start_at": "2026-12-10"},
        )
        assert detached_ad_moved.start_at == "2026-12-10"
        assert detached_ad_moved.end_at == "2026-12-11"

        # Toggle all_day -> timed formats due_at as a timestamp (not bare date)
        all_day_todo = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "todo",
                "title": "All-Day Task",
                "start_at": "2026-12-07",
                "end_at": "2026-12-08",
                "due_at": "2026-12-09",
                "all_day": True,
                "recurrence": {"rrule": "FREQ=WEEKLY;COUNT=2"},
            }
        )
        detached_timed = await svc.edit_occurrence_single(
            all_day_todo.id,
            "2026-12-14",
            {"all_day": False},
        )
        assert detached_timed.all_day is False
        assert detached_timed.start_at == "2026-12-14T00:00:00+00:00"
        assert detached_timed.due_at == "2026-12-16T00:00:00+00:00"
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_edit_occurrence_single_multiday_all_day_to_timed_preserves_civil_midnight_across_dst():
    """Converting a multi-day all-day series to timed across spring-forward DST keeps civil 00:00 end_at."""
    svc = LocalCalendarService(Path(":memory:"))
    try:
        cal = await svc.create_calendar(
            {"name": "NY Offsite", "timezone": "America/New_York"}
        )
        master = await svc.create_item(
            {
                "calendar_id": cal.id,
                "kind": "event",
                "title": "Spring Summit",
                "start_at": "2026-02-28",
                "end_at": "2026-03-03",  # 3 civil days
                "all_day": True,
                "timezone": "America/New_York",
                "recurrence": {"rrule": "FREQ=WEEKLY;COUNT=3"},
            }
        )
        # Occurrence starting Sat 2026-03-07 crosses US DST spring-forward on Sun 2026-03-08
        detached = await svc.edit_occurrence_single(
            master.id,
            "2026-03-07",
            {"all_day": False},
        )
        assert detached.all_day is False
        assert detached.start_at == "2026-03-07T00:00:00-05:00"
        assert detached.end_at == "2026-03-10T00:00:00-04:00"
    finally:
        svc.close()
