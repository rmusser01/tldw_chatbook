"""A named calendar day and an elapsed interval make different promises."""

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from tldw_chatbook.Scheduling.services.briefing_clock import daily_slot, next_daily_slot
from tldw_chatbook.Scheduling.services.briefing_projection import (
    next_briefing_eligibility,
)

LA = "America/Los_Angeles"


@pytest.mark.parametrize(
    ("day", "clock", "zone", "utc"),
    [
        ("2027-03-14", "02:30", LA, "2027-03-14T10:00Z"),
        ("2027-11-07", "01:30", LA, "2027-11-07T08:30Z"),
        ("2027-03-14", "08:00", LA, "2027-03-14T15:00Z"),
        ("2027-03-14", "08:00", "Asia/Kathmandu", "2027-03-14T02:15Z"),
        ("2027-10-03", "02:10", "Australia/Lord_Howe", "2027-10-02T15:30Z"),
        ("2011-12-30", "00:00", "Pacific/Apia", None),
    ],
)
def test_slot(day, clock, zone, utc):
    assert daily_slot(date.fromisoformat(day), clock, zone) == (
        datetime.fromisoformat(utc) if utc else None
    )


@pytest.mark.parametrize(
    ("hhmm", "zone"),
    [
        ("08:00", "Unknown/No"),
        ("12:00", "../etc"),
        ("24:00", LA),
        ("05:60", LA),
        ("8:30", LA),
        ("00:00 ", LA),
        ("０８:00", LA),
        ("08:30", None),
    ],
)
def test_reject_invalid(hhmm, zone):
    with pytest.raises(ValueError):
        daily_slot(date(2027, 1, 1), hhmm, zone)


def test_overdue_only_today_activation_and_consumed_date():
    now = datetime(2027, 11, 7, 9, 30, tzinfo=UTC)
    first = now - timedelta(hours=1)

    def slot(activation, claimed=None):
        return next_daily_slot(
            now=now.astimezone(ZoneInfo("Asia/Tokyo")),
            activated_at=activation,
            last_claimed=claimed,
            hhmm="01:30",
            timezone=LA,
        )

    assert slot(first - timedelta(days=4)) == first
    tomorrow = datetime(2027, 11, 8, 9, 30, tzinfo=UTC)
    assert slot(first) == tomorrow
    assert slot(first - timedelta(days=4), date(2027, 11, 7)) == tomorrow
    with pytest.raises(ValueError):
        slot(first.replace(tzinfo=None))


@pytest.mark.parametrize("seconds", [9000, 43200, 86400, 604800])
def test_elapsed_from_latest_attempt_is_absolute(seconds):
    before = datetime(2027, 3, 13, 8, tzinfo=ZoneInfo(LA))
    row = {"briefing_cadence_seconds": seconds}
    assert next_briefing_eligibility(row, now=before) == before
    row.update(last_completed_at=before - timedelta(days=1), last_attempt_at=before)
    assert next_briefing_eligibility(row, now=before) == before.astimezone(
        UTC
    ) + timedelta(seconds=seconds)


def test_fixed_ignores_manual_history():
    now = datetime(2027, 3, 14, 14, tzinfo=UTC)
    row = dict(
        briefing_cadence_seconds=None,
        briefing_local_time="08:00",
        briefing_timezone=LA,
        briefing_activated_at="2027-03-12T14:00Z",
        last_attempt_at=now,
    )
    assert next_briefing_eligibility(row, now=now) == datetime(
        2027, 3, 14, 15, tzinfo=UTC
    )
