"""Pure Textual-free loader and state models for the Home Upcoming Calendar widget."""

from __future__ import annotations

import inspect
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from typing import Any, Literal

EMPTY_CALENDAR_UPCOMING_MESSAGE = "No upcoming calendar items in the next 7 days."
LOADING_CALENDAR_UPCOMING_MESSAGE = "Loading upcoming calendar items..."

_LOCAL_TENANT_ID = "local"
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class HomeCalendarUpcomingRow:
    """Immutable view-model row for one upcoming Calendar item on Home."""

    row_id: str
    item_id: str
    calendar_item_id: int | None
    title: str
    when_label: str
    badge_label: str
    anchor_date_iso: str
    source_owner: str


@dataclass(frozen=True, slots=True)
class HomeCalendarUpcomingState:
    """Immutable state snapshot rendered by ``HomeCalendarUpcomingWidget``."""

    status: Literal["loading", "ready", "empty", "unavailable"]
    source_mode: Literal["local", "server"]
    rows: tuple[HomeCalendarUpcomingRow, ...]
    total_count: int
    message: str


def _sanitize_title(raw: str, max_chars: int = 80) -> str:
    """Collapse control characters and newlines into a single trimmed line."""
    text = str(raw or "")
    cleaned_chars = [
        " " if (ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch).startswith("C")) else ch
        for ch in text
    ]
    collapsed = _WHITESPACE_RE.sub(" ", "".join(cleaned_chars)).strip()
    if not collapsed:
        return "Untitled"
    if max_chars <= 0:
        return ""
    if len(collapsed) <= max_chars:
        return collapsed
    if max_chars == 1:
        return collapsed[:1]
    return f"{collapsed[: max_chars - 1].rstrip()}…"


def _badge_for_item(item: Any) -> str:
    """Return a concise kind/ownership badge for a calendar view item."""
    source_owner = str(getattr(item, "source_owner", "") or "").strip().lower()
    if source_owner == "linked_projection":
        return "Schedule"
    if source_owner == "provider":
        return "External"
    kind = str(getattr(item, "kind", "") or "").strip().lower()
    if kind == "todo":
        return "Todo"
    return "Event"


def _parse_temporal(value: Any) -> tuple[date | datetime | None, bool]:
    """Parse an ISO date/datetime string or date/datetime into ``(parsed, is_date_only)``."""
    if value is None:
        return (None, False)
    if isinstance(value, datetime):
        return (value, False)
    if isinstance(value, date):
        return (value, True)
    if not isinstance(value, str):
        return (None, False)
    text = value.strip()
    if not text:
        return (None, False)
    try:
        if "T" in text or "t" in text or " " in text:
            return (datetime.fromisoformat(text), False)
        return (date.fromisoformat(text), True)
    except ValueError:
        return (None, False)


def _extract_civil_date(parsed: date | datetime) -> date:
    """Extract the civil calendar date without shifting all-day timestamps across timezones."""
    if isinstance(parsed, datetime):
        return parsed.date()
    return parsed


def _to_utc_datetime(parsed: datetime) -> datetime:
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _format_day_prefix(target_date: date, today: date) -> str:
    if target_date == today:
        return "Today"
    if target_date == today + timedelta(days=1):
        return "Tomorrow"
    return f"{target_date.strftime('%a %b')} {target_date.day}"


def _format_when_label(item: Any, now_local: datetime) -> tuple[str, str]:
    """Format a compact local-timezone display timestamp and ``YYYY-MM-DD`` anchor date."""
    local_tz = now_local.tzinfo or timezone.utc
    today = now_local.date()
    raw_anchor = getattr(item, "start_at", None) or getattr(item, "due_at", None)
    is_all_day = bool(getattr(item, "all_day", False))

    parsed, is_date_only = _parse_temporal(raw_anchor)
    if parsed is None:
        return ("Upcoming", today.isoformat())

    if is_all_day or is_date_only:
        target_date = _extract_civil_date(parsed)
        day_prefix = _format_day_prefix(target_date, today)
        return (f"{day_prefix} (All day)", target_date.isoformat())

    assert isinstance(parsed, datetime)
    local_dt = _to_utc_datetime(parsed).astimezone(local_tz)
    target_date = local_dt.date()
    day_prefix = _format_day_prefix(target_date, today)
    return (f"{day_prefix} {local_dt.strftime('%H:%M')}", target_date.isoformat())


def _item_is_upcoming(
    item: Any,
    now_local: datetime,
    now_utc: datetime,
    window_end_local: datetime,
) -> bool:
    """Return True when an item falls in the local upcoming window (keeping in-progress & today all-day)."""
    local_tz = now_local.tzinfo or timezone.utc
    raw_start = getattr(item, "start_at", None) or getattr(item, "due_at", None)
    raw_end = getattr(item, "end_at", None)
    is_all_day = bool(getattr(item, "all_day", False))

    start_parsed, start_is_date_only = _parse_temporal(raw_start)
    if start_parsed is None:
        return False

    if is_all_day or start_is_date_only:
        start_date = _extract_civil_date(start_parsed)
        end_date: date | None = None
        if raw_end is not None:
            end_parsed, _ = _parse_temporal(raw_end)
            if end_parsed is not None:
                end_date = _extract_civil_date(end_parsed)
        eff_end = (
            end_date
            if (end_date is not None and end_date > start_date)
            else (start_date + timedelta(days=1))
        )
        return eff_end > now_local.date() and start_date < window_end_local.date()

    assert isinstance(start_parsed, datetime)
    start_utc = _to_utc_datetime(start_parsed)
    window_end_utc = _to_utc_datetime(window_end_local)
    if start_utc >= window_end_utc:
        return False

    end_utc: datetime | None = None
    if raw_end is not None:
        end_parsed, end_is_date_only = _parse_temporal(raw_end)
        if isinstance(end_parsed, datetime):
            end_utc = _to_utc_datetime(end_parsed)
        elif isinstance(end_parsed, date) and end_is_date_only:
            end_utc = datetime.combine(end_parsed, time.min, tzinfo=local_tz).astimezone(
                timezone.utc
            )

    if end_utc is not None and end_utc > start_utc:
        return end_utc >= now_utc

    eff_utc = start_utc
    if getattr(item, "start_at", None) is not None:
        raw_due = getattr(item, "due_at", None)
        if raw_due is not None:
            due_parsed, _ = _parse_temporal(raw_due)
            if isinstance(due_parsed, datetime):
                due_utc = _to_utc_datetime(due_parsed)
                if due_utc > eff_utc:
                    eff_utc = due_utc
    return eff_utc >= now_utc


def _sort_key_for_upcoming_item(item: Any, local_tz: tzinfo) -> tuple[datetime, str]:
    item_id = str(getattr(item, "id", "") or "")
    raw_anchor = getattr(item, "start_at", None) or getattr(item, "due_at", None)
    is_all_day = bool(getattr(item, "all_day", False))
    parsed, is_date_only = _parse_temporal(raw_anchor)
    if parsed is None:
        return (datetime.max.replace(tzinfo=timezone.utc), item_id)
    if is_all_day or is_date_only:
        civil_date = _extract_civil_date(parsed)
        dt_utc = datetime.combine(civil_date, time.min, tzinfo=local_tz).astimezone(
            timezone.utc
        )
        return (dt_utc, item_id)
    assert isinstance(parsed, datetime)
    return (_to_utc_datetime(parsed), item_id)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _has_items(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, set, frozenset, dict)):
        return bool(value)
    try:
        return any(True for _ in value)
    except TypeError:
        return bool(value)


async def _has_any_local_scheduled_items(scheduling_service: Any) -> bool:
    """Probe local scheduling sources without constructing Calendar services.

    Returns ``True`` conservatively when a probe fails so real tasks are never hidden.
    """
    if scheduling_service is None:
        return False

    has_projection_attrs = any(
        hasattr(scheduling_service, attr)
        for attr in ("watchlist_projection", "briefing_projection", "dreams_projection")
    )

    list_tasks = getattr(scheduling_service, "list_tasks", None)
    if callable(list_tasks):
        try:
            raw_tasks = await _maybe_await(
                list_tasks(
                    owner_id=_LOCAL_TENANT_ID,
                    include_projections=not has_projection_attrs,
                )
            )
            if _has_items(raw_tasks):
                return True
        except Exception:  # noqa: BLE001 - conservative fallback
            return True

    if has_projection_attrs:
        for attr_name in (
            "watchlist_projection",
            "briefing_projection",
            "dreams_projection",
        ):
            projection = getattr(scheduling_service, attr_name, None)
            list_jobs = getattr(projection, "list_jobs", None)
            if not callable(list_jobs):
                continue
            try:
                raw_jobs = await _maybe_await(list_jobs(owner_id=_LOCAL_TENANT_ID))
                if _has_items(raw_jobs):
                    return True
            except Exception:  # noqa: BLE001 - conservative fallback
                return True

    sched_db = getattr(scheduling_service, "db", None)
    list_automations = getattr(sched_db, "list_automation_definitions", None)
    if callable(list_automations):
        try:
            raw_autos = await _maybe_await(
                list_automations(owner_id=_LOCAL_TENANT_ID)
            )
            if _has_items(raw_autos):
                return True
        except Exception:  # noqa: BLE001 - conservative fallback
            return True

    return False


def _unavailable_message_for_error(exc: BaseException, source_mode: str) -> str:
    """Map exceptions by type to fixed redacted copy (never interpolating raw ``str(exc)``)."""
    from tldw_chatbook.Calendar_Interop.errors import (  # noqa: PLC0415
        CalendarPermissionDenied,
        CalendarRouteDisabledError,
    )
    from tldw_chatbook.runtime_policy.types import PolicyDeniedError  # noqa: PLC0415
    from tldw_chatbook.tldw_api.exceptions import AuthenticationError  # noqa: PLC0415

    if isinstance(exc, CalendarRouteDisabledError):
        return "Calendar is not enabled on the server."
    if isinstance(exc, (AuthenticationError, CalendarPermissionDenied)):
        return "Sign in or check Calendar server permissions."
    if isinstance(exc, PolicyDeniedError):
        return "Calendar access is blocked by runtime policy."
    if source_mode == "server":
        return "Calendar unavailable on server."
    return "Local calendar unavailable."


def _supports_mode_kwarg(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "mode":
            return True
    return False


async def load_home_calendar_upcoming(
    app: Any,
    *,
    now: datetime | None = None,
    limit: int = 5,
    days: int = 7,
) -> HomeCalendarUpcomingState:
    """Load the next ``days`` of upcoming Calendar items without creating a local DB on fresh profiles."""
    if app is None:
        return HomeCalendarUpcomingState(
            status="empty",
            source_mode="local",
            rows=(),
            total_count=0,
            message=EMPTY_CALENDAR_UPCOMING_MESSAGE,
        )

    try:
        get_active_source = app.get_calendar_active_source
    except AttributeError:
        get_active_source = None

    try:
        get_existing_scope = app.get_existing_calendar_scope_service
    except AttributeError:
        get_existing_scope = None

    try:
        has_local_db_fn = app.has_local_calendar_db
    except AttributeError:
        has_local_db_fn = None

    try:
        scheduling_service = app.scheduling_service
    except AttributeError:
        scheduling_service = None

    raw_source: Any = None
    if callable(get_active_source):
        try:
            raw_source = get_active_source()
        except Exception:  # noqa: BLE001
            raw_source = None
    normalized_source = str(raw_source or "local").strip().lower()
    source_mode: Literal["local", "server"] = (
        "server" if normalized_source == "server" else "local"
    )

    existing_scope: Any = None
    if callable(get_existing_scope):
        try:
            existing_scope = get_existing_scope()
        except Exception:  # noqa: BLE001
            existing_scope = None

    # Fresh-profile local fast path: zero DB creation, zero Calendar_Interop imports.
    if source_mode == "local" and existing_scope is None and callable(has_local_db_fn):
        try:
            has_db = bool(has_local_db_fn())
        except Exception:  # noqa: BLE001
            has_db = True
        if not has_db:
            has_scheduled = await _has_any_local_scheduled_items(scheduling_service)
            if not has_scheduled:
                return HomeCalendarUpcomingState(
                    status="empty",
                    source_mode="local",
                    rows=(),
                    total_count=0,
                    message=EMPTY_CALENDAR_UPCOMING_MESSAGE,
                )

    scope = existing_scope
    if scope is None:
        try:
            scope = app.calendar_scope_service
        except AttributeError:
            scope = None
        except Exception as exc:  # noqa: BLE001
            return HomeCalendarUpcomingState(
                status="unavailable",
                source_mode=source_mode,
                rows=(),
                total_count=0,
                message=_unavailable_message_for_error(exc, source_mode),
            )

    if scope is None:
        return HomeCalendarUpcomingState(
            status="empty",
            source_mode=source_mode,
            rows=(),
            total_count=0,
            message=EMPTY_CALENDAR_UPCOMING_MESSAGE,
        )

    safe_limit = max(0, int(limit))
    safe_days = max(1, int(days))

    if now is None:
        now_local = datetime.now().astimezone()
    elif now.tzinfo is None:
        now_local = now.astimezone()
    else:
        now_local = now

    local_tz = now_local.tzinfo or timezone.utc
    now_utc = now_local.astimezone(timezone.utc)
    local_day_start_utc = datetime.combine(
        now_local.date(), time.min, tzinfo=local_tz
    ).astimezone(timezone.utc)
    civil_day_start_utc = datetime.combine(
        now_local.date(), time.min, tzinfo=timezone.utc
    )
    query_start_utc = min(now_utc, local_day_start_utc, civil_day_start_utc)
    window_end_local = now_local + timedelta(days=safe_days)
    query_end_utc = now_utc + timedelta(days=safe_days)

    peek_fn = getattr(scope, "peek_agenda", None)
    if not callable(peek_fn):
        peek_fn = getattr(scope, "get_agenda", None)
    if not callable(peek_fn):
        return HomeCalendarUpcomingState(
            status="empty",
            source_mode=source_mode,
            rows=(),
            total_count=0,
            message=EMPTY_CALENDAR_UPCOMING_MESSAGE,
        )

    call_kwargs: dict[str, Any] = {"include_scheduled_tasks": True}
    if _supports_mode_kwarg(peek_fn):
        call_kwargs["mode"] = source_mode

    try:
        response = await _maybe_await(
            peek_fn(
                query_start_utc.isoformat(),
                query_end_utc.isoformat(),
                **call_kwargs,
            )
        )
    except Exception as exc:  # noqa: BLE001
        return HomeCalendarUpcomingState(
            status="unavailable",
            source_mode=source_mode,
            rows=(),
            total_count=0,
            message=_unavailable_message_for_error(exc, source_mode),
        )

    raw_items = list(getattr(response, "items", ()) or ())
    filtered_items = [
        item
        for item in raw_items
        if _item_is_upcoming(item, now_local, now_utc, window_end_local)
    ]
    filtered_items.sort(key=lambda item: _sort_key_for_upcoming_item(item, local_tz))

    total_count = len(filtered_items)
    rows: list[HomeCalendarUpcomingRow] = []
    for idx, item in enumerate(filtered_items[:safe_limit]):
        when_label, anchor_date_iso = _format_when_label(item, now_local)
        raw_cal_item_id = getattr(item, "calendar_item_id", None)
        if raw_cal_item_id is None or isinstance(raw_cal_item_id, bool):
            calendar_item_id = None
        else:
            try:
                calendar_item_id = int(raw_cal_item_id)
            except (TypeError, ValueError):
                calendar_item_id = None
        rows.append(
            HomeCalendarUpcomingRow(
                row_id=f"cal-row-{idx}",
                item_id=str(getattr(item, "id", "") or ""),
                calendar_item_id=calendar_item_id,
                title=_sanitize_title(str(getattr(item, "title", "") or "")),
                when_label=when_label,
                badge_label=_badge_for_item(item),
                anchor_date_iso=anchor_date_iso,
                source_owner=str(getattr(item, "source_owner", "") or "tldw"),
            )
        )

    if not rows:
        return HomeCalendarUpcomingState(
            status="empty",
            source_mode=source_mode,
            rows=(),
            total_count=0,
            message=EMPTY_CALENDAR_UPCOMING_MESSAGE,
        )

    return HomeCalendarUpcomingState(
        status="ready",
        source_mode=source_mode,
        rows=tuple(rows),
        total_count=total_count,
        message="",
    )


__all__ = [
    "EMPTY_CALENDAR_UPCOMING_MESSAGE",
    "LOADING_CALENDAR_UPCOMING_MESSAGE",
    "HomeCalendarUpcomingRow",
    "HomeCalendarUpcomingState",
    "load_home_calendar_upcoming",
]
