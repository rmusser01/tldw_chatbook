"""Pure Python 3.12 stdlib recurrence parsing and window expansion engine."""

from __future__ import annotations

import calendar
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tldw_chatbook.Calendar_Interop.constants import (
    MAX_EXPANDED_OCCURRENCES,
    MAX_QUERY_WINDOW_DAYS,
    MAX_RRULE_INTERVAL,
)
from tldw_chatbook.Calendar_Interop.errors import CalendarValidationError

_SUPPORTED_FREQS = frozenset({"DAILY", "WEEKLY", "MONTHLY"})
_WEEKDAY_TO_INDEX: dict[str, int] = {
    "MO": 0,
    "TU": 1,
    "WE": 2,
    "TH": 3,
    "FR": 4,
    "SA": 5,
    "SU": 6,
}
_BYDAY_TOKEN_RE = re.compile(r"^([+-]?\d+)?(MO|TU|WE|TH|FR|SA|SU)$")
_INT_TOKEN_RE = re.compile(r"^[+-]?\d+$")
_COMPLEX_BY_CLAUSES = frozenset(
    {
        "BYSETPOS",
        "BYYEARDAY",
        "BYWEEKNO",
        "BYMONTH",
        "BYMONTHDAY",
        "BYHOUR",
        "BYMINUTE",
        "BYSECOND",
    }
)
_KNOWN_RRULE_KEYS = (
    frozenset({"FREQ", "INTERVAL", "COUNT", "UNTIL", "WKST", "BYDAY"})
    | _COMPLEX_BY_CLAUSES
)


def validate_timezone_name(tz_name: str) -> ZoneInfo:
    """Validate an IANA timezone name and return its ``ZoneInfo``."""
    if not isinstance(tz_name, str) or not tz_name or tz_name != tz_name.strip():
        raise CalendarValidationError(f"Unsupported calendar timezone: {tz_name!r}")
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise CalendarValidationError(f"Unsupported calendar timezone: {tz_name}") from exc


def parse_temporal_value(value: str | date | datetime) -> tuple[date | datetime, bool]:
    """Parse an ISO date or datetime into ``(parsed, is_date_only)``."""
    if isinstance(value, datetime):
        return value, False
    if isinstance(value, date):
        return value, True
    if not isinstance(value, str):
        raise CalendarValidationError(f"Invalid ISO date or timestamp: {value!r}")
    text = value.strip()
    if not text:
        raise CalendarValidationError("Empty calendar temporal value")
    try:
        if "T" in text or "t" in text or " " in text:
            return datetime.fromisoformat(text), False
        return date.fromisoformat(text), True
    except ValueError as exc:
        raise CalendarValidationError(f"Invalid ISO date or timestamp: {value}") from exc


def resolve_timed_temporal(
    value: str | date | datetime,
    fallback_tz: tzinfo,
) -> datetime:
    """Resolve a timed temporal value, preserving explicit offsets when present."""
    parsed, is_date_only = parse_temporal_value(value)
    if is_date_only:
        assert isinstance(parsed, date)
        return datetime.combine(parsed, time.min, tzinfo=fallback_tz)
    assert isinstance(parsed, datetime)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=fallback_tz)
    return parsed


def _normalize_in_zone(local_date: date, local_time: time, tz: tzinfo) -> datetime:
    """Materialize a wall-clock date/time in ``tz``, normalizing DST spring-forward gaps."""
    wall = datetime.combine(local_date, local_time, tzinfo=tz)
    if isinstance(tz, ZoneInfo):
        return wall.astimezone(timezone.utc).astimezone(tz)
    return wall


def _add_elapsed_duration(start_dt: datetime, duration: timedelta, tz: tzinfo) -> datetime:
    """Add an elapsed duration across DST transitions using UTC arithmetic."""
    return (start_dt.astimezone(timezone.utc) + duration).astimezone(tz)


@dataclass(frozen=True, slots=True)
class LocalRecurrenceRule:
    """Validated subset of RFC 5545 RRULE supported by local Calendar expansion."""

    freq: str
    interval: int = 1
    count: int | None = None
    until: date | datetime | None = None
    wkst: str = "MO"
    byday: tuple[str, ...] = ()
    complex_clauses: tuple[str, ...] = ()

    @classmethod
    def from_rrule(cls, rrule: str, *, strict: bool = True) -> LocalRecurrenceRule:
        """Parse and validate an RFC 5545 ``RRULE`` string."""
        if not isinstance(rrule, str) or not rrule.strip():
            raise CalendarValidationError("RRULE cannot be empty")
        text = rrule.strip()
        if text[:6].upper() == "RRULE:":
            text = text[6:].strip()
        if not text:
            raise CalendarValidationError("RRULE cannot be empty")

        parts: dict[str, str] = {}
        for raw_part in text.split(";"):
            part = raw_part.strip()
            if not part:
                continue
            if "=" not in part:
                raise CalendarValidationError(f"Malformed RRULE segment: {part!r}")
            raw_key, raw_val = part.split("=", 1)
            key = raw_key.strip().upper()
            val = raw_val.strip()
            if not key or not val:
                raise CalendarValidationError(f"Malformed RRULE segment: {part!r}")
            if key in parts:
                raise CalendarValidationError(f"Duplicate RRULE key: {key}")
            if key not in _KNOWN_RRULE_KEYS:
                raise CalendarValidationError(f"Unsupported RRULE part: {key}")
            parts[key] = val

        freq_raw = parts.get("FREQ")
        if not freq_raw:
            raise CalendarValidationError("RRULE requires FREQ")
        freq = freq_raw.upper()
        if freq not in _SUPPORTED_FREQS:
            raise CalendarValidationError(f"Unsupported RRULE FREQ: {freq_raw}")

        interval = 1
        if "INTERVAL" in parts:
            if not _INT_TOKEN_RE.match(parts["INTERVAL"]):
                raise CalendarValidationError(
                    f"Invalid RRULE INTERVAL: {parts['INTERVAL']}"
                )
            try:
                interval = int(parts["INTERVAL"])
            except ValueError as exc:
                raise CalendarValidationError(
                    f"Invalid RRULE INTERVAL: {parts['INTERVAL']}"
                ) from exc
            if interval < 1 or interval > MAX_RRULE_INTERVAL:
                raise CalendarValidationError(
                    f"RRULE INTERVAL must be between 1 and {MAX_RRULE_INTERVAL}"
                )

        count: int | None = None
        if "COUNT" in parts:
            if not _INT_TOKEN_RE.match(parts["COUNT"]):
                raise CalendarValidationError(
                    f"Invalid RRULE COUNT: {parts['COUNT']}"
                )
            try:
                count = int(parts["COUNT"])
            except ValueError as exc:
                raise CalendarValidationError(
                    f"Invalid RRULE COUNT: {parts['COUNT']}"
                ) from exc
            if count < 1:
                raise CalendarValidationError("RRULE COUNT must be >= 1")

        until: date | datetime | None = None
        if "UNTIL" in parts:
            parsed_until, _ = parse_temporal_value(parts["UNTIL"])
            until = parsed_until

        if count is not None and until is not None:
            raise CalendarValidationError("RRULE cannot specify both COUNT and UNTIL")

        wkst = "MO"
        if "WKST" in parts:
            wkst = parts["WKST"].upper()
            if wkst not in _WEEKDAY_TO_INDEX:
                raise CalendarValidationError(f"Invalid RRULE WKST: {parts['WKST']}")

        complex_clauses: list[str] = []
        byday: list[str] = []
        if "BYDAY" in parts:
            raw_byday = parts["BYDAY"].upper()
            tokens = [tok.strip() for tok in raw_byday.split(",") if tok.strip()]
            if not tokens:
                raise CalendarValidationError("RRULE BYDAY cannot be empty")
            has_ordinal = False
            for token in tokens:
                match = _BYDAY_TOKEN_RE.match(token)
                if not match:
                    raise CalendarValidationError(f"Invalid RRULE BYDAY token: {token}")
                ordinal_str, weekday = match.groups()
                if ordinal_str is not None:
                    if int(ordinal_str) == 0:
                        raise CalendarValidationError(f"Invalid RRULE BYDAY ordinal: {token}")
                    has_ordinal = True
                if weekday not in byday:
                    byday.append(weekday)

            if has_ordinal or freq != "WEEKLY":
                if strict:
                    raise CalendarValidationError(
                        f"Unsupported BYDAY clause for {freq}: {parts['BYDAY']}"
                    )
                complex_clauses.append(f"BYDAY={raw_byday}")
                byday.clear()

        for clause_key in sorted(parts.keys() & _COMPLEX_BY_CLAUSES):
            if strict:
                raise CalendarValidationError(f"Unsupported RRULE clause: {clause_key}")
            complex_clauses.append(f"{clause_key}={parts[clause_key]}")

        return cls(
            freq=freq,
            interval=interval,
            count=count,
            until=until,
            wkst=wkst,
            byday=tuple(byday),
            complex_clauses=tuple(complex_clauses),
        )

    def to_rrule(self) -> str:
        """Serialize this recurrence rule back to a canonical RFC 5545 ``RRULE`` string."""
        if self.complex_clauses:
            raise CalendarValidationError(
                "Cannot serialize recurrence rule with unsupported complex clauses"
            )
        if self.count is not None and self.until is not None:
            raise CalendarValidationError("RRULE cannot specify both COUNT and UNTIL")

        freq = self.freq.strip().upper()
        if freq not in _SUPPORTED_FREQS:
            raise CalendarValidationError(f"Unsupported RRULE FREQ: {self.freq}")
        if self.interval < 1 or self.interval > MAX_RRULE_INTERVAL:
            raise CalendarValidationError(
                f"RRULE INTERVAL must be between 1 and {MAX_RRULE_INTERVAL}"
            )
        if self.count is not None and self.count < 1:
            raise CalendarValidationError("RRULE COUNT must be >= 1")

        wkst = self.wkst.strip().upper()
        if wkst not in _WEEKDAY_TO_INDEX:
            raise CalendarValidationError(f"Invalid RRULE WKST: {self.wkst}")

        normalized_byday: list[str] = []
        if self.byday:
            if freq != "WEEKLY":
                raise CalendarValidationError(
                    f"Unsupported BYDAY clause for {freq}: {','.join(self.byday)}"
                )
            for raw_day in self.byday:
                day = raw_day.strip().upper()
                if day not in _WEEKDAY_TO_INDEX:
                    raise CalendarValidationError(f"Invalid RRULE BYDAY token: {raw_day}")
                if day not in normalized_byday:
                    normalized_byday.append(day)

        segments = [f"FREQ={freq}"]
        if self.interval != 1:
            segments.append(f"INTERVAL={self.interval}")
        if normalized_byday:
            segments.append(f"BYDAY={','.join(normalized_byday)}")
        if wkst != "MO":
            segments.append(f"WKST={wkst}")
        if self.count is not None:
            segments.append(f"COUNT={self.count}")
        elif self.until is not None:
            if isinstance(self.until, datetime):
                until_utc = (
                    self.until.astimezone(timezone.utc)
                    if self.until.tzinfo is not None
                    else self.until.replace(tzinfo=timezone.utc)
                )
                segments.append(f"UNTIL={until_utc.isoformat()}")
            else:
                segments.append(f"UNTIL={self.until.isoformat()}")

        return ";".join(segments)


@dataclass(frozen=True, slots=True)
class RecurrenceOccurrence:
    """Single expanded occurrence within a query window."""

    occurrence_index: int
    start_at: date | datetime
    end_at: date | datetime | None


@dataclass(frozen=True, slots=True)
class RecurrenceExpansionResult:
    """Result of expanding a recurrence set over a bounded query window."""

    occurrences: list[RecurrenceOccurrence]
    partial: bool
    warnings: list[str]


def validate_query_window(
    start_at: str | date | datetime,
    end_at: str | date | datetime,
    *,
    max_days: int = MAX_QUERY_WINDOW_DAYS,
) -> tuple[datetime, datetime]:
    """Validate and parse a query window bounded by ``MAX_QUERY_WINDOW_DAYS``."""
    start_dt = resolve_timed_temporal(start_at, timezone.utc)
    end_dt = resolve_timed_temporal(end_at, timezone.utc)
    try:
        start_utc = start_dt.astimezone(timezone.utc)
        end_utc = end_dt.astimezone(timezone.utc)
    except OverflowError as exc:
        raise CalendarValidationError("Query window timestamp is out of range") from exc
    if end_utc <= start_utc:
        raise CalendarValidationError("Query window end_at must be after start_at")
    if (end_utc - start_utc) > timedelta(days=max_days):
        raise CalendarValidationError(
            f"Query window cannot exceed {max_days} days"
        )
    return start_dt, end_dt


def all_day_overlaps_window(
    occ_start: date,
    occ_end: date | None,
    win_start: datetime,
    win_end: datetime,
    *,
    civil_tz: tzinfo,
    date_only_bounds: tuple[date, date] | None = None,
) -> bool:
    """Check whether an all-day civil range overlaps ``[win_start, win_end)``."""
    if occ_end is not None and occ_end > occ_start:
        eff_end = occ_end
    else:
        try:
            eff_end = occ_start + timedelta(days=1)
        except OverflowError:
            eff_end = date.max
    if date_only_bounds is not None:
        win_start_date, win_end_date = date_only_bounds
        return occ_start < win_end_date and eff_end > win_start_date
    start_utc = _normalize_in_zone(occ_start, time.min, civil_tz).astimezone(timezone.utc)
    end_utc = _normalize_in_zone(eff_end, time.min, civil_tz).astimezone(timezone.utc)
    win_start_utc = win_start.astimezone(timezone.utc)
    win_end_utc = win_end.astimezone(timezone.utc)
    return start_utc < win_end_utc and end_utc > win_start_utc


def timed_overlaps_window(
    occ_start: datetime,
    occ_end: datetime | None,
    win_start: datetime,
    win_end: datetime,
) -> bool:
    """Check whether a timed event or point instant overlaps ``[win_start, win_end)``."""
    start_utc = occ_start.astimezone(timezone.utc)
    win_start_utc = win_start.astimezone(timezone.utc)
    win_end_utc = win_end.astimezone(timezone.utc)
    if occ_end is None:
        return win_start_utc <= start_utc < win_end_utc
    end_utc = occ_end.astimezone(timezone.utc)
    if end_utc <= start_utc:
        return win_start_utc <= start_utc < win_end_utc
    return start_utc < win_end_utc and end_utc > win_start_utc


def resolve_all_day_civil_tz(
    timezone_name: str | None,
    win_start_dt: datetime,
    window_timezone: str | None,
) -> tzinfo:
    """Resolve the civil timezone used to interpret floating all-day dates."""
    if window_timezone is not None:
        return validate_timezone_name(window_timezone)
    if win_start_dt.tzinfo is not None and win_start_dt.utcoffset() != timedelta(0):
        return win_start_dt.tzinfo
    if timezone_name is not None:
        return validate_timezone_name(timezone_name)
    return timezone.utc


def _parse_exdate_sets(
    exdate: Sequence[str | date | datetime] | None,
    *,
    all_day: bool,
    tz: tzinfo,
) -> tuple[set[date], set[datetime]]:
    ex_dates: set[date] = set()
    ex_utcs: set[datetime] = set()
    if not exdate:
        return ex_dates, ex_utcs
    for raw in exdate:
        parsed, is_date_only = parse_temporal_value(raw)
        if all_day:
            if is_date_only:
                assert isinstance(parsed, date)
                ex_dates.add(parsed)
            else:
                assert isinstance(parsed, datetime)
                aware = parsed if parsed.tzinfo else parsed.replace(tzinfo=tz)
                ex_dates.add(aware.astimezone(tz).date())
        else:
            if is_date_only:
                assert isinstance(parsed, date)
                ex_dates.add(parsed)
            else:
                assert isinstance(parsed, datetime)
                aware = parsed if parsed.tzinfo else parsed.replace(tzinfo=tz)
                ex_utcs.add(aware.astimezone(timezone.utc))
    return ex_dates, ex_utcs


def _parse_rdate_values(
    rdate: Sequence[str | date | datetime] | None,
    *,
    all_day: bool,
    tz: tzinfo,
    anchor_time: time,
) -> list[date | datetime]:
    values: list[date | datetime] = []
    if not rdate:
        return values
    for raw in rdate:
        parsed, is_date_only = parse_temporal_value(raw)
        if all_day:
            if is_date_only:
                assert isinstance(parsed, date)
                values.append(parsed)
            else:
                assert isinstance(parsed, datetime)
                aware = parsed if parsed.tzinfo else parsed.replace(tzinfo=tz)
                values.append(aware.astimezone(tz).date())
        else:
            if is_date_only:
                assert isinstance(parsed, date)
                values.append(_normalize_in_zone(parsed, anchor_time, tz))
            else:
                assert isinstance(parsed, datetime)
                if parsed.tzinfo is None:
                    values.append(_normalize_in_zone(parsed.date(), parsed.time(), tz))
                elif isinstance(tz, ZoneInfo):
                    values.append(parsed.astimezone(tz))
                else:
                    values.append(parsed)
    return values


def _is_excluded(
    candidate: date | datetime,
    *,
    all_day: bool,
    tz: tzinfo,
    ex_dates: set[date],
    ex_utcs: set[datetime],
) -> bool:
    if all_day:
        assert isinstance(candidate, date)
        return candidate in ex_dates
    assert isinstance(candidate, datetime)
    if candidate.astimezone(timezone.utc) in ex_utcs:
        return True
    if ex_dates and candidate.astimezone(tz).date() in ex_dates:
        return True
    return False


def _add_unique_warning(warnings: list[str], message: str) -> None:
    if message not in warnings:
        warnings.append(message)


def _expand_rrule_dates(
    rule: LocalRecurrenceRule,
    *,
    d0: date,
    anchor_time: time,
    all_day: bool,
    tz: tzinfo,
    civil_tz: tzinfo,
    duration_days: int,
    end_date_duration: timedelta | None,
    timed_duration: timedelta | None,
    date_only_bounds: tuple[date, date] | None,
    win_start_dt: datetime,
    win_end_dt: datetime,
    ex_dates: set[date],
    ex_utcs: set[datetime],
    max_occurrences: int,
) -> tuple[list[tuple[int, date | datetime]], int]:
    """Generate rule occurrences overlapping the window in O(1) seek time.

    Returns ``(collected, highest_rule_index)`` where ``collected`` may contain
    up to ``max_occurrences + 1`` entries so callers detect truncation accurately.
    """
    win_start_utc = win_start_dt.astimezone(timezone.utc)
    win_end_utc = win_end_dt.astimezone(timezone.utc)
    if all_day:
        win_start_local_date = win_start_utc.astimezone(civil_tz).date()
    else:
        win_start_local_date = win_start_utc.astimezone(tz).date()

    until_utc: datetime | None = None
    until_date: date | None = None
    if rule.until is not None:
        if isinstance(rule.until, datetime):
            aware_u = rule.until if rule.until.tzinfo else rule.until.replace(tzinfo=tz)
            until_utc = aware_u.astimezone(timezone.utc)
            if all_day:
                until_date = until_utc.astimezone(civil_tz).date()
        else:
            until_date = rule.until

    try:
        target_date = win_start_local_date - timedelta(days=duration_days + 2)
    except OverflowError:
        target_date = date.min
    collected: list[tuple[int, date | datetime]] = []
    highest_idx = -1

    def _within_until(cand_date: date, cand_dt: datetime | None) -> bool:
        if until_utc is not None:
            if all_day:
                assert until_date is not None
                return cand_date <= until_date
            assert cand_dt is not None
            return cand_dt.astimezone(timezone.utc) <= until_utc
        if until_date is not None:
            if all_day:
                return cand_date <= until_date
            assert cand_dt is not None
            return cand_dt.astimezone(tz).date() <= until_date
        return True

    def _materialize(cand_date: date) -> tuple[date | datetime, datetime]:
        if all_day:
            start_utc = _normalize_in_zone(cand_date, time.min, civil_tz).astimezone(timezone.utc)
            return cand_date, start_utc
        dt = _normalize_in_zone(cand_date, anchor_time, tz)
        return dt, dt.astimezone(timezone.utc)

    def _overlaps_window(cand_val: date | datetime) -> bool:
        if all_day:
            assert isinstance(cand_val, date)
            try:
                occ_end = (cand_val + end_date_duration) if end_date_duration is not None else None
            except OverflowError:
                occ_end = date.max
            return all_day_overlaps_window(
                cand_val,
                occ_end,
                win_start_dt,
                win_end_dt,
                civil_tz=civil_tz,
                date_only_bounds=date_only_bounds,
            )
        assert isinstance(cand_val, datetime)
        try:
            occ_end_dt = (
                _add_elapsed_duration(cand_val, timed_duration, cand_val.tzinfo or tz)
                if timed_duration is not None
                else None
            )
        except OverflowError:
            occ_end_dt = datetime.max.replace(tzinfo=timezone.utc)
        return timed_overlaps_window(cand_val, occ_end_dt, win_start_dt, win_end_dt)

    if rule.freq == "DAILY":
        k = 0
        if target_date > d0:
            k = max(0, (target_date - d0).days // rule.interval)
        while True:
            if rule.count is not None and k >= rule.count:
                break
            try:
                cand_date = d0 + timedelta(days=k * rule.interval)
                cand_val, cand_utc = _materialize(cand_date)
            except OverflowError:
                break
            if cand_utc >= win_end_utc:
                break
            if not _within_until(cand_date, cand_val if isinstance(cand_val, datetime) else None):
                break
            highest_idx = max(highest_idx, k)
            if (
                _overlaps_window(cand_val)
                and not _is_excluded(cand_val, all_day=all_day, tz=tz, ex_dates=ex_dates, ex_utcs=ex_utcs)
            ):
                collected.append((k, cand_val))
                if len(collected) > max_occurrences:
                    break
            k += 1
        return collected, highest_idx

    if rule.freq == "MONTHLY":
        total_months0 = d0.year * 12 + (d0.month - 1)
        k = 0
        if target_date > d0:
            diff_months = (target_date.year * 12 + (target_date.month - 1)) - total_months0
            k = max(0, (diff_months // rule.interval) - 1)
        while True:
            if rule.count is not None and k >= rule.count:
                break
            m_total = total_months0 + k * rule.interval
            year, month_zero = divmod(m_total, 12)
            month = month_zero + 1
            if year < date.min.year or year > date.max.year:
                break
            day = min(d0.day, calendar.monthrange(year, month)[1])
            try:
                cand_date = date(year, month, day)
                cand_val, cand_utc = _materialize(cand_date)
            except (OverflowError, ValueError):
                break
            if cand_utc >= win_end_utc:
                break
            if not _within_until(cand_date, cand_val if isinstance(cand_val, datetime) else None):
                break
            highest_idx = max(highest_idx, k)
            if (
                _overlaps_window(cand_val)
                and not _is_excluded(cand_val, all_day=all_day, tz=tz, ex_dates=ex_dates, ex_utcs=ex_utcs)
            ):
                collected.append((k, cand_val))
                if len(collected) > max_occurrences:
                    break
            k += 1
        return collected, highest_idx

    # FREQ=WEEKLY
    wkst_idx = _WEEKDAY_TO_INDEX[rule.wkst]
    byday_set = (
        {_WEEKDAY_TO_INDEX[code] for code in rule.byday}
        if rule.byday
        else {d0.weekday()}
    )
    week_offsets = [off for off in range(7) if (wkst_idx + off) % 7 in byday_set]
    try:
        w0_start = d0 - timedelta(days=(d0.weekday() - wkst_idx) % 7)
    except OverflowError as exc:
        raise CalendarValidationError(
            f"Recurrence anchor date {d0.isoformat()} is out of supported range"
        ) from exc
    c0 = sum(1 for off in week_offsets if (w0_start + timedelta(days=off)) >= d0)
    per_week = len(week_offsets)

    w = 0
    if target_date > w0_start:
        w = max(0, (target_date - w0_start).days // (7 * rule.interval))

    while True:
        try:
            w_start = w0_start + timedelta(days=w * 7 * rule.interval)
        except OverflowError:
            break
        occ_idx = 0 if w == 0 else c0 + (w - 1) * per_week
        stop = False
        for off in week_offsets:
            try:
                cand_date = w_start + timedelta(days=off)
            except OverflowError:
                stop = True
                break
            if w == 0 and cand_date < d0:
                continue
            idx = occ_idx
            occ_idx += 1
            if rule.count is not None and idx >= rule.count:
                stop = True
                break
            try:
                cand_val, cand_utc = _materialize(cand_date)
            except OverflowError:
                stop = True
                break
            if cand_utc >= win_end_utc:
                stop = True
                break
            if not _within_until(cand_date, cand_val if isinstance(cand_val, datetime) else None):
                stop = True
                break
            highest_idx = max(highest_idx, idx)
            if (
                _overlaps_window(cand_val)
                and not _is_excluded(cand_val, all_day=all_day, tz=tz, ex_dates=ex_dates, ex_utcs=ex_utcs)
            ):
                collected.append((idx, cand_val))
                if len(collected) > max_occurrences:
                    stop = True
                    break
        if stop:
            break
        w += 1

    return collected, highest_idx


def expand_recurrence_set(
    item_start: str | date | datetime,
    item_end: str | date | datetime | None,
    all_day: bool,
    timezone_name: str | None,
    rrule: str | None,
    rdate: Sequence[str | date | datetime] | None,
    exdate: Sequence[str | date | datetime] | None,
    window_start: str | date | datetime,
    window_end: str | date | datetime,
    max_occurrences: int = MAX_EXPANDED_OCCURRENCES,
    *,
    window_timezone: str | None = None,
) -> RecurrenceExpansionResult:
    """Expand an item's RRULE + RDATE - EXDATE set within a validated query window."""
    if max_occurrences < 1:
        raise CalendarValidationError("max_occurrences must be at least 1")

    win_start_raw, win_start_is_date = parse_temporal_value(window_start)
    win_end_raw, win_end_is_date = parse_temporal_value(window_end)
    win_start_dt, win_end_dt = validate_query_window(window_start, window_end)
    date_only_bounds: tuple[date, date] | None = None
    if all_day and win_start_is_date and win_end_is_date:
        assert isinstance(win_start_raw, date) and isinstance(win_end_raw, date)
        date_only_bounds = (win_start_raw, win_end_raw)

    item_tz: tzinfo
    if timezone_name is not None:
        item_tz = validate_timezone_name(timezone_name)
    else:
        item_tz = timezone.utc

    civil_tz = resolve_all_day_civil_tz(timezone_name, win_start_dt, window_timezone)
    warnings: list[str] = []
    partial = False

    if all_day:
        start_parsed, start_is_date = parse_temporal_value(item_start)
        if start_is_date:
            assert isinstance(start_parsed, date)
            d0 = start_parsed
        else:
            assert isinstance(start_parsed, datetime)
            aware_s = start_parsed if start_parsed.tzinfo else start_parsed.replace(tzinfo=item_tz)
            d0 = aware_s.astimezone(item_tz).date()

        end_date_duration: timedelta | None = None
        if item_end is not None:
            end_parsed, end_is_date = parse_temporal_value(item_end)
            if end_is_date:
                assert isinstance(end_parsed, date)
                end_d = end_parsed
            else:
                assert isinstance(end_parsed, datetime)
                aware_e = end_parsed if end_parsed.tzinfo else end_parsed.replace(tzinfo=item_tz)
                end_d = aware_e.astimezone(item_tz).date()
            end_date_duration = max(timedelta(0), end_d - d0)
        timed_duration: timedelta | None = None
        duration_days = end_date_duration.days if end_date_duration is not None else 1
        anchor_time = time.min
        effective_tz: tzinfo = civil_tz
    else:
        parsed_start, start_is_date = parse_temporal_value(item_start)
        if timezone_name is not None:
            effective_tz = item_tz
            start_dt = resolve_timed_temporal(item_start, effective_tz).astimezone(effective_tz)
        else:
            if not start_is_date and isinstance(parsed_start, datetime) and parsed_start.tzinfo is not None:
                effective_tz = parsed_start.tzinfo
                start_dt = parsed_start
            else:
                effective_tz = timezone.utc
                start_dt = resolve_timed_temporal(item_start, effective_tz)

        d0 = start_dt.date()
        anchor_time = start_dt.time()
        end_date_duration = None
        timed_duration = None
        if item_end is not None:
            end_dt = resolve_timed_temporal(item_end, effective_tz)
            timed_duration = max(
                timedelta(0),
                end_dt.astimezone(timezone.utc) - start_dt.astimezone(timezone.utc),
            )
            duration_days = timed_duration.days + 1
        else:
            duration_days = 0

    ex_dates, ex_utcs = _parse_exdate_sets(exdate, all_day=all_day, tz=effective_tz)

    rule: LocalRecurrenceRule | None = None
    if rrule is not None and rrule.strip():
        rule = LocalRecurrenceRule.from_rrule(rrule, strict=False)

    candidates: list[tuple[int, date | datetime]] = []
    highest_rule_idx = -1

    if rule is None:
        anchor_val: date | datetime = d0 if all_day else start_dt
        highest_rule_idx = 0
        if not _is_excluded(anchor_val, all_day=all_day, tz=effective_tz, ex_dates=ex_dates, ex_utcs=ex_utcs):
            candidates.append((0, anchor_val))
    elif rule.complex_clauses:
        partial = True
        _add_unique_warning(
            warnings,
            (
                "Recurrence rule contains unsupported clauses "
                f"({', '.join(rule.complex_clauses)}); only anchor/RDATE occurrences in window were evaluated"
            ),
        )
        anchor_val = d0 if all_day else start_dt
        highest_rule_idx = 0
        if not _is_excluded(anchor_val, all_day=all_day, tz=effective_tz, ex_dates=ex_dates, ex_utcs=ex_utcs):
            candidates.append((0, anchor_val))
    else:
        raw_candidates, highest_rule_idx = _expand_rrule_dates(
            rule,
            d0=d0,
            anchor_time=anchor_time,
            all_day=all_day,
            tz=effective_tz,
            civil_tz=civil_tz,
            duration_days=duration_days,
            end_date_duration=end_date_duration,
            timed_duration=timed_duration,
            date_only_bounds=date_only_bounds,
            win_start_dt=win_start_dt,
            win_end_dt=win_end_dt,
            ex_dates=ex_dates,
            ex_utcs=ex_utcs,
            max_occurrences=max_occurrences,
        )
        candidates = raw_candidates

    # Materialize overlaps for rule/anchor candidates and track seen keys for RDATE dedup
    in_window: list[tuple[datetime, int, RecurrenceOccurrence]] = []
    seen_keys: set[date | datetime] = set()

    def _to_occurrence_and_sort_key(
        idx: int, val: date | datetime
    ) -> tuple[datetime, RecurrenceOccurrence, date | datetime] | None:
        if all_day:
            assert isinstance(val, date)
            try:
                occ_end = (val + end_date_duration) if end_date_duration is not None else None
            except OverflowError as exc:
                raise CalendarValidationError(
                    "Recurrence occurrence end date exceeds supported range"
                ) from exc
            if not all_day_overlaps_window(
                val,
                occ_end,
                win_start_dt,
                win_end_dt,
                civil_tz=civil_tz,
                date_only_bounds=date_only_bounds,
            ):
                return None
            sort_dt = _normalize_in_zone(val, time.min, civil_tz).astimezone(timezone.utc)
            return sort_dt, RecurrenceOccurrence(occurrence_index=idx, start_at=val, end_at=occ_end), val
        assert isinstance(val, datetime)
        try:
            occ_end_dt = (
                _add_elapsed_duration(val, timed_duration, val.tzinfo or effective_tz)
                if timed_duration is not None
                else None
            )
        except OverflowError as exc:
            raise CalendarValidationError(
                "Recurrence occurrence end timestamp exceeds supported range"
            ) from exc
        if not timed_overlaps_window(val, occ_end_dt, win_start_dt, win_end_dt):
            return None
        utc_key = val.astimezone(timezone.utc)
        return utc_key, RecurrenceOccurrence(occurrence_index=idx, start_at=val, end_at=occ_end_dt), utc_key

    for idx, val in candidates:
        built = _to_occurrence_and_sort_key(idx, val)
        if built is None:
            continue
        sort_dt, occ, key = built
        if key in seen_keys:
            continue
        seen_keys.add(key)
        in_window.append((sort_dt, idx, occ))

    next_rdate_idx = max(highest_rule_idx + 1, (rule.count or 0) if rule is not None else 0)
    for rval in _parse_rdate_values(rdate, all_day=all_day, tz=effective_tz, anchor_time=anchor_time):
        if _is_excluded(rval, all_day=all_day, tz=effective_tz, ex_dates=ex_dates, ex_utcs=ex_utcs):
            continue
        built = _to_occurrence_and_sort_key(next_rdate_idx, rval)
        if built is None:
            continue
        sort_dt, occ, key = built
        if key in seen_keys:
            continue
        seen_keys.add(key)
        in_window.append((sort_dt, next_rdate_idx, occ))
        next_rdate_idx += 1

    in_window.sort(key=lambda entry: (entry[0], entry[1]))
    if len(in_window) > max_occurrences:
        in_window = in_window[:max_occurrences]
        partial = True
        _add_unique_warning(
            warnings, f"Occurrence expansion reached limit of {max_occurrences} items"
        )

    return RecurrenceExpansionResult(
        occurrences=[entry[2] for entry in in_window],
        partial=partial,
        warnings=warnings,
    )


def _normalize_civil_date(value: str | date | datetime, civil_tz: tzinfo) -> date:
    parsed, is_date_only = parse_temporal_value(value)
    if is_date_only:
        assert isinstance(parsed, date)
        return parsed
    assert isinstance(parsed, datetime)
    aware = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=civil_tz)
    return aware.astimezone(civil_tz).date()


def _normalize_rule_until(
    rule_until: date | datetime | None,
    *,
    all_day: bool,
    tz: tzinfo,
    civil_tz: tzinfo,
) -> tuple[datetime | None, date | None]:
    until_utc: datetime | None = None
    until_date: date | None = None
    if rule_until is not None:
        if isinstance(rule_until, datetime):
            aware_u = rule_until if rule_until.tzinfo else rule_until.replace(tzinfo=tz)
            until_utc = aware_u.astimezone(timezone.utc)
            if all_day:
                until_date = until_utc.astimezone(civil_tz).date()
        else:
            until_date = rule_until
    return until_utc, until_date


def count_rule_occurrences_before(
    rule: LocalRecurrenceRule,
    *,
    anchor_start: str | date | datetime,
    split_start: str | date | datetime,
    all_day: bool,
    tz: tzinfo,
    civil_tz: tzinfo,
) -> int:
    """Count rule-generated occurrences strictly before ``split_start``.

    Stepping the rule's own progression directly keeps ``COUNT`` splits exact even
    when earlier ``EXDATE``s or synthetic-index ``RDATE``s exist.
    """
    if rule.complex_clauses:
        raise CalendarValidationError(
            "Cannot count occurrences for recurrence with unsupported complex clauses"
        )
    if rule.count is not None and rule.until is not None:
        raise CalendarValidationError("RRULE cannot specify both COUNT and UNTIL")

    if all_day:
        d0 = _normalize_civil_date(anchor_start, civil_tz)
        anchor_time = time.min
        split_date = _normalize_civil_date(split_start, civil_tz)
        split_utc = _normalize_in_zone(split_date, time.min, civil_tz).astimezone(
            timezone.utc
        )
        if split_date <= d0:
            return 0
    else:
        anchor_dt = resolve_timed_temporal(anchor_start, tz).astimezone(tz)
        d0 = anchor_dt.date()
        anchor_time = anchor_dt.time()
        anchor_utc = anchor_dt.astimezone(timezone.utc)
        split_dt = resolve_timed_temporal(split_start, tz).astimezone(tz)
        split_date = split_dt.date()
        split_utc = split_dt.astimezone(timezone.utc)
        if split_utc <= anchor_utc:
            return 0

    until_utc, until_date = _normalize_rule_until(
        rule.until, all_day=all_day, tz=tz, civil_tz=civil_tz
    )

    eff_limit_date = split_date
    if until_date is not None and until_date < eff_limit_date:
        eff_limit_date = until_date
    elif until_utc is not None:
        until_local_date = until_utc.astimezone(civil_tz if all_day else tz).date()
        if until_local_date < eff_limit_date:
            eff_limit_date = until_local_date
    try:
        safe_target_date = eff_limit_date - timedelta(days=2)
    except OverflowError:
        safe_target_date = date.min

    def _within_until(cand_date: date, cand_dt: datetime | None) -> bool:
        if until_utc is not None:
            if all_day:
                assert until_date is not None
                return cand_date <= until_date
            assert cand_dt is not None
            return cand_dt.astimezone(timezone.utc) <= until_utc
        if until_date is not None:
            if all_day:
                return cand_date <= until_date
            assert cand_dt is not None
            return cand_dt.astimezone(tz).date() <= until_date
        return True

    def _is_before_split(cand_date: date, cand_dt: datetime | None) -> bool:
        if all_day:
            return cand_date < split_date
        assert cand_dt is not None
        return cand_dt.astimezone(timezone.utc) < split_utc

    if rule.freq == "DAILY":
        k = 0
        if safe_target_date > d0:
            k = max(0, (safe_target_date - d0).days // rule.interval)
            if rule.count is not None and k >= rule.count:
                return rule.count
        count_before = k
        while True:
            if rule.count is not None and k >= rule.count:
                break
            try:
                cand_date = d0 + timedelta(days=k * rule.interval)
                cand_dt = (
                    None if all_day else _normalize_in_zone(cand_date, anchor_time, tz)
                )
            except OverflowError:
                break
            if not _within_until(cand_date, cand_dt):
                break
            if not _is_before_split(cand_date, cand_dt):
                break
            count_before = k + 1
            k += 1
        return count_before

    if rule.freq == "MONTHLY":
        total_months0 = d0.year * 12 + (d0.month - 1)
        k = 0
        if safe_target_date > d0:
            diff_months = (
                safe_target_date.year * 12 + (safe_target_date.month - 1)
            ) - total_months0
            k = max(0, (diff_months // rule.interval) - 2)
            if rule.count is not None and k >= rule.count:
                return rule.count
        count_before = k
        while True:
            if rule.count is not None and k >= rule.count:
                break
            m_total = total_months0 + k * rule.interval
            year, month_zero = divmod(m_total, 12)
            month = month_zero + 1
            if year < date.min.year or year > date.max.year:
                break
            day = min(d0.day, calendar.monthrange(year, month)[1])
            try:
                cand_date = date(year, month, day)
                cand_dt = (
                    None if all_day else _normalize_in_zone(cand_date, anchor_time, tz)
                )
            except (OverflowError, ValueError):
                break
            if not _within_until(cand_date, cand_dt):
                break
            if not _is_before_split(cand_date, cand_dt):
                break
            count_before = k + 1
            k += 1
        return count_before

    # FREQ=WEEKLY
    wkst_idx = _WEEKDAY_TO_INDEX[rule.wkst]
    byday_set = (
        {_WEEKDAY_TO_INDEX[code] for code in rule.byday}
        if rule.byday
        else {d0.weekday()}
    )
    week_offsets = [off for off in range(7) if (wkst_idx + off) % 7 in byday_set]
    try:
        w0_start = d0 - timedelta(days=(d0.weekday() - wkst_idx) % 7)
    except OverflowError as exc:
        raise CalendarValidationError(
            f"Recurrence anchor date {d0.isoformat()} is out of supported range"
        ) from exc
    c0 = sum(1 for off in week_offsets if (w0_start + timedelta(days=off)) >= d0)
    per_week = len(week_offsets)

    w = 0
    count_before = 0
    try:
        first_step_end = w0_start + timedelta(days=7 * rule.interval)
    except OverflowError:
        first_step_end = None
    if first_step_end is not None and safe_target_date > first_step_end:
        safe_w = max(0, (safe_target_date - w0_start).days // (7 * rule.interval) - 1)
        if safe_w >= 1:
            occ_before_safe_w = c0 + (safe_w - 1) * per_week
            if rule.count is not None and occ_before_safe_w >= rule.count:
                return rule.count
            w = safe_w
            count_before = occ_before_safe_w

    while True:
        try:
            w_start = w0_start + timedelta(days=w * 7 * rule.interval)
        except OverflowError:
            break
        occ_idx = 0 if w == 0 else c0 + (w - 1) * per_week
        stop = False
        for off in week_offsets:
            try:
                cand_date = w_start + timedelta(days=off)
            except OverflowError:
                stop = True
                break
            if w == 0 and cand_date < d0:
                continue
            idx = occ_idx
            occ_idx += 1
            if rule.count is not None and idx >= rule.count:
                stop = True
                break
            try:
                cand_dt = (
                    None if all_day else _normalize_in_zone(cand_date, anchor_time, tz)
                )
            except OverflowError:
                stop = True
                break
            if not _within_until(cand_date, cand_dt):
                stop = True
                break
            if not _is_before_split(cand_date, cand_dt):
                stop = True
                break
            count_before = idx + 1
        if stop:
            break
        w += 1

    return count_before


def split_rrule_at(
    rule: LocalRecurrenceRule,
    *,
    anchor_start: str | date | datetime,
    split_start: str | date | datetime,
    all_day: bool,
    tz: tzinfo,
    civil_tz: tzinfo,
) -> tuple[LocalRecurrenceRule | None, LocalRecurrenceRule]:
    """Split ``rule`` at ``split_start`` into ``(parent_rule, child_rule)``.

    Returns ``(None, rule)`` when ``split_start <= anchor_start`` so callers can
    update the master series in place without emitting an invalid ``UNTIL < d0``.
    """
    if rule.complex_clauses:
        raise CalendarValidationError(
            "Cannot split recurrence with unsupported complex clauses"
        )
    if rule.count is not None and rule.until is not None:
        raise CalendarValidationError("RRULE cannot specify both COUNT and UNTIL")

    if all_day:
        anchor_date = _normalize_civil_date(anchor_start, civil_tz)
        split_date = _normalize_civil_date(split_start, civil_tz)
        if split_date <= anchor_date:
            return None, rule
        parent_until: date | datetime = split_date - timedelta(days=1)
        if rule.until is not None:
            _, existing_until_date = _normalize_rule_until(
                rule.until, all_day=True, tz=tz, civil_tz=civil_tz
            )
            if existing_until_date is not None and existing_until_date < parent_until:
                parent_until = existing_until_date
    else:
        anchor_utc = resolve_timed_temporal(anchor_start, tz).astimezone(timezone.utc)
        split_utc = resolve_timed_temporal(split_start, tz).astimezone(timezone.utc)
        if split_utc <= anchor_utc:
            return None, rule
        parent_until_dt = (split_utc - timedelta(seconds=1)).astimezone(timezone.utc)
        parent_until = parent_until_dt
        if rule.until is not None:
            existing_until_utc, existing_until_date = _normalize_rule_until(
                rule.until, all_day=False, tz=tz, civil_tz=civil_tz
            )
            if existing_until_utc is not None and existing_until_utc < parent_until_dt:
                parent_until = existing_until_utc
            elif (
                existing_until_date is not None
                and parent_until_dt.astimezone(tz).date() > existing_until_date
            ):
                parent_until = existing_until_date

    parent_rule = LocalRecurrenceRule(
        freq=rule.freq,
        interval=rule.interval,
        count=None,
        until=parent_until,
        wkst=rule.wkst,
        byday=rule.byday,
    )

    if rule.count is not None:
        consumed = count_rule_occurrences_before(
            rule,
            anchor_start=anchor_start,
            split_start=split_start,
            all_day=all_day,
            tz=tz,
            civil_tz=civil_tz,
        )
        child_count: int | None = max(1, rule.count - consumed)
        child_until: date | datetime | None = None
    else:
        child_count = None
        child_until = rule.until

    child_rule = LocalRecurrenceRule(
        freq=rule.freq,
        interval=rule.interval,
        count=child_count,
        until=child_until,
        wkst=rule.wkst,
        byday=rule.byday,
    )
    return parent_rule, child_rule


def partition_temporal_list(
    values: Sequence[str] | None,
    *,
    split_start: str | date | datetime,
    all_day: bool,
    tz: tzinfo,
    civil_tz: tzinfo,
    exclude_equal_from_after: bool = False,
) -> tuple[list[str], list[str]]:
    """Partition ``rdate``/``exdate`` strings into ``(before_split, at_or_after_split)``."""
    if not values:
        return [], []

    before: list[str] = []
    after: list[str] = []

    if all_day:
        split_date = _normalize_civil_date(split_start, civil_tz)
        for raw in values:
            entry_date = _normalize_civil_date(raw, civil_tz)
            if entry_date < split_date:
                before.append(raw)
            elif entry_date == split_date:
                if not exclude_equal_from_after:
                    after.append(raw)
            else:
                after.append(raw)
        return before, after

    split_dt = resolve_timed_temporal(split_start, tz).astimezone(tz)
    split_utc = split_dt.astimezone(timezone.utc)
    split_local_date = split_dt.date()

    for raw in values:
        parsed, is_date_only = parse_temporal_value(raw)
        if is_date_only:
            assert isinstance(parsed, date)
            if parsed < split_local_date:
                before.append(raw)
            elif parsed == split_local_date:
                if not exclude_equal_from_after:
                    after.append(raw)
            else:
                after.append(raw)
        else:
            assert isinstance(parsed, datetime)
            aware = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=tz)
            entry_utc = aware.astimezone(timezone.utc)
            if entry_utc < split_utc:
                before.append(raw)
            elif entry_utc == split_utc:
                if not exclude_equal_from_after:
                    after.append(raw)
            else:
                after.append(raw)

    return before, after
