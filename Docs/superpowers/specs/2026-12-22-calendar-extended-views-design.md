# Calendar Extended Views (Month, Day, Free-Busy) & Occurrence Exception Editor Design

**Task:** `TASK-47974`
**ADR:** [ADR-431](../../../backlog/decisions/431-calendar-extended-views-and-occurrence-exceptions.md) (amends [ADR-386](../../../backlog/decisions/386-calendar-local-server-interop-and-screen.md))
**Date:** 2026-12-22
**Branch / Worktree:** `feat/calendar-views-exceptions` (`.worktrees/calendar-views-exceptions`)

## 1. Goal & Scope

Expand the `F11` Calendar workbench (`CalendarScreen`) with:

1. **Three new keyboard-navigable planning views** working identically in `local` and `server` modes over existing `get_agenda` queries:
   - **Month (`4`)** — 7-column Mon–Sun calendar grid with per-day item counts, concise titles, focused-day highlight, and `Enter` drill-down into Day view.
   - **Day (`5`)** — Single-day timeline with an All-day strip and chronological timed schedule interspersed with explicit `Free` gap rows.
   - **Free-busy (`6`)** — 7-day week availability overview showing merged non-cancelled busy intervals and computed free windows (`08:00–20:00`, plus out-of-hours busy visibility).
2. **Full 3-scope recurring occurrence editing and cancellation** in `local` mode:
   - On `e` (Edit): `This occurrence only`, `This and following`, or `Entire series`.
   - On `d` (Delete): `Cancel this occurrence` (`EXDATE`) or `Delete entire series`.
   - Zero SQLite schema bump (`SCHEMA_VERSION` remains `2`), atomic DB transactions, DST-safe `EXDATE` and `RRULE` splitting.
3. **Honest `server` mode capability gating:**
   - Month, Day, and Free-busy views work identically against `tldw_server` via `get_agenda`.
   - Occurrence-level exceptions are capability-gated off in `server` mode (since `tldw_server#3019` exposes no `GET /items/{id}` and omits `rrule`/`exdate` from `/views/agenda`), degrading cleanly to series-locked editing with an explicit notice banner without losing edits or corrupting server recurrences.

### Out of Scope
- `tldw_server` backend changes or server-side `/views/free-busy` endpoints.
- SQLite schema migrations (`SCHEMA_VERSION` stays `2`; zero `Calendar_Interop/recovery.py` or `Backup_Recovery` changes).
- Outbound CalDAV write-back (deferred to `TASK-47975`).
- Complex RFC 5545 `BYSETPOS` / `BYYEARDAY` / ordinal `BYDAY` splitting (rejected fail-closed with `CalendarValidationError`).

---

## 2. Backend & Recurrence Architecture

### 2.1 `LocalRecurrenceRule.to_rrule()` and `split_rrule_at()` (`Calendar_Interop/recurrence.py`)

Add two pure, deterministic helpers to `tldw_chatbook/Calendar_Interop/recurrence.py`:

1. **`LocalRecurrenceRule.to_rrule(self) -> str`**
   - Rejects non-empty `self.complex_clauses` with `CalendarValidationError` (cannot safely re-serialize unsupported complex clauses).
   - Rejects invalid state where both `count` and `until` are set.
   - Emits canonical RFC 5545 `RRULE` segments:
     - `FREQ=<DAILY|WEEKLY|MONTHLY>`
     - `INTERVAL=<n>` (omitted when `1`)
     - `BYDAY=<comma-separated>` (when non-empty)
     - `WKST=<day>` (omitted when `"MO"`)
     - `COUNT=<n>` OR `UNTIL=<YYYY-MM-DD | YYYY-MM-DDTHH:MM:SS+00:00>` (UTC ISO format for `datetime`, civil ISO date for `date`, guaranteed to round-trip losslessly through `LocalRecurrenceRule.from_rrule(..., strict=True)`).

2. **`count_rule_occurrences_before(...) -> int` and `split_rrule_at(...) -> tuple[LocalRecurrenceRule | None, LocalRecurrenceRule]`**
   - Parameters:
     - `rule: LocalRecurrenceRule`
     - `anchor_start: date | datetime` (master item's original `start_at` or `due_at` parsed in `tz` / `civil_tz`)
     - `split_start: date | datetime` (the selected occurrence's start)
     - `all_day: bool`
     - `tz: tzinfo`
     - `civil_tz: tzinfo`
   - Validation:
     - If `rule.complex_clauses`: raise `CalendarValidationError("Cannot split recurrence with unsupported complex clauses")`.
   - Boundary check (**Audit Fix #1**):
     - Compare `split_start` vs `anchor_start` (`split_date <= anchor_date` for `all_day`, `split_utc <= anchor_utc` for timed).
     - If `split_start <= anchor_start`, return `(None, rule)` — caller updates the master series in place instead of emitting a broken `UNTIL < d0`.
   - `parent_rule` (master truncated strictly before `split_start`):
     - `all_day`: `parent_until = split_date - timedelta(days=1)`.
     - timed: `parent_until = (split_utc - timedelta(seconds=1)).astimezone(timezone.utc)`.
     - Construct `LocalRecurrenceRule(freq=rule.freq, interval=rule.interval, count=None, until=parent_until, wkst=rule.wkst, byday=rule.byday)`.
   - `child_rule` (new series starting at the edited occurrence):
     - If `rule.count is not None`: compute `consumed_before_split` directly by stepping the rule's own `DAILY`/`WEEKLY`/`MONTHLY` generator strictly before `split_start` (independent of `occurrence_index` so `RDATE` occurrences — which receive synthetic indices `>= highest_rule_idx + 1` — and excluded `EXDATE`s — which still consume `k` — never miscompute `COUNT`). Set `remaining = max(1, rule.count - consumed_before_split)`.
     - If `rule.count is None`: preserve `until=rule.until`.
     - Preserve `freq`, `interval`, `wkst`, `byday`.

3. **`partition_temporal_list(values, *, split_start, all_day, tz, civil_tz, exclude_equal_from_after=False) -> tuple[list[str], list[str]]`**
   - Splits `rdate` or `exdate` entries cleanly into `(before_split, at_or_after_split)`.
   - For `exdate`, `exclude_equal_from_after=True` ensures the edited occurrence itself is not excluded from the newly created split series.

### 2.2 Atomic DB Transaction Support (`Calendar_Interop/local_calendar_db.py`)

**Audit Fix #2:** Extract `LocalCalendarDB.create_item_in_tx(self, conn: sqlite3.Connection, ..., timestamp: str | None = None) -> CalendarItemRow` from `LocalCalendarDB.create_item(...)`, and have `create_item(...)` delegate to `create_item_in_tx(...)` inside `with self.transaction() as conn:`.
Also add `LocalCalendarDB.touch_item_updated_at_in_tx(self, conn: sqlite3.Connection, item_id: int, *, timestamp: str | None = None) -> CalendarItemRow` (since `update_item_in_tx(conn, item_id, {})` returns early without bumping `updated_at`), so recurrence-only master mutations (`EXDATE` / `UNTIL`) advance `calendar_items.updated_at` cleanly for downstream sync/mirroring change detection.
- `SCHEMA_VERSION` remains `2`. No table or column additions; zero `Calendar_Interop/recovery.py` or `Backup_Recovery` edits.

### 2.3 Local Service Occurrence Exception Methods (`Calendar_Interop/local_calendar_service.py`)

Add three atomic methods to `LocalCalendarService`:

1. **`async def cancel_occurrence(self, item_id: int, occurrence_start: str) -> CalendarItemResponse`**
   - Enforces `calendar.items.update.local`.
   - Validates `occurrence_start` via `parse_temporal_value`.
   - Inside one `with self.db.transaction() as conn:`:
     - Loads `current = self.db.get_item_in_tx(conn, item_id)` and checks `self._ensure_mutable_item(current)`.
     - Loads `rec = self.db.get_recurrence_in_tx(conn, item_id)`; raises `CalendarValidationError` if the item has no recurrence.
     - Normalizes the exclusion token using the effective timezone (`rec.timezone or current.timezone or cal.timezone`): `YYYY-MM-DD` for `all_day`, UTC ISO timestamp for timed.
     - Deduplicates against existing `exdate` (comparing civil date for `all_day`, UTC instant for timed) and appends if not already present.
     - Removes any matching timestamp from `rdate` (so cancelling an `RDATE`-sourced occurrence works cleanly without reappearing).
     - Calls `self.db.upsert_recurrence_in_tx(...)` and `self.db.touch_item_updated_at_in_tx(conn, item_id, timestamp=now)` and returns `_item_row_to_response_in_tx(conn, updated)`.

2. **`async def edit_occurrence_single(self, item_id: int, occurrence_start: str, payload: CalendarItemUpdateRequest | Mapping[str, Any]) -> CalendarItemResponse`**
   - Enforces `calendar.items.update.local`.
   - Validates `occurrence_start` and coerces `payload` as `CalendarItemUpdateRequest`.
   - Inside one `with self.db.transaction() as conn:`:
     - Loads master item + recurrence (`_ensure_mutable_item`, requires recurrence).
     - Appends normalized `occurrence_start` to master's `exdate` (and removes from `rdate` if matching) via `upsert_recurrence_in_tx`, and bumps master's timestamp via `touch_item_updated_at_in_tx(conn, item_id, timestamp=now)`.
     - Computes detached item fields by merging master defaults (title, description, location, timezone, all_day, status, merged base+overlay tags, calendar_id) with the clicked occurrence's temporal anchor:
       - If the master is a `due_at`-only recurring `todo` (`current.start_at is None` and `current.due_at is not None`), anchor defaults to `start_at=None, end_at=None, due_at=occurrence_start`.
       - Otherwise anchor defaults to `start_at=occurrence_start`, with `end_at` derived from `occurrence_start + master_duration` (preserving civil day span for `all_day` and UTC elapsed duration for timed items).
       - Overlay any fields explicitly in `payload.model_fields_set`. If `start_at` is in `fields_set` and `end_at` is NOT in `fields_set` (and master had an `end_at`), shift `end_at` by the master's duration relative to the new `start_at` so `end_at` never falls before `start_at`. Validate via `_validate_temporal_fields`.
     - Builds detached metadata copying master metadata (stripping transient view keys `item_start_at`, `item_due_at`) plus:
       ```python
       {
           "recurrence_exception_of": item_id,
           "recurrence_original_start": normalized_occurrence_start,
       }
       ```
     - Inserts the detached non-recurring item atomically via `self.db.create_item_in_tx(conn, ..., copied_from_item_id=item_id, recurrence=None, timestamp=now)`.
     - Returns `_item_row_to_response_in_tx(conn, created)`.

3. **`async def edit_occurrence_following(self, item_id: int, occurrence_start: str, payload: CalendarItemUpdateRequest | Mapping[str, Any]) -> CalendarItemResponse`**
   - Enforces `calendar.items.update.local`.
   - Validates `occurrence_start` and coerces `payload` as `CalendarItemUpdateRequest`.
   - Inside one `with self.db.transaction() as conn:`:
     - Loads master item + recurrence (`_ensure_mutable_item`, requires recurrence). If `rec.rrule is None`, raises `CalendarValidationError("Cannot split a recurrence without an RRULE; edit this occurrence or the entire series instead.")`.
     - Resolves master anchor (`current.start_at` for events, `current.start_at or current.due_at` for recurring todos) and parses `LocalRecurrenceRule.from_rrule(rec.rrule, strict=False)` (so `complex_clauses` triggers `CalendarValidationError` inside `split_rrule_at`).
     - Calls `parent_rule, child_rule = split_rrule_at(...)`.
     - **If `parent_rule is None`** (`split_start <= anchor_start`): delegates to in-place update of the master item (applying scalar patch fields, tag overlays, and optional `payload.recurrence` if provided) inside the same transaction and returns the updated master response.
     - **Otherwise:**
       - Partitions `rec.rdate` and `rec.exdate` around `split_start` (`exclude_equal_from_after=True` for `exdate`).
       - Updates master recurrence with `rrule=parent_rule.to_rrule()`, `rdate=before_rdates or None`, `exdate=before_exdates or None`, and calls `touch_item_updated_at_in_tx(conn, item_id, timestamp=now)`.
       - Builds new series fields from master + occurrence anchor (with the same `due_at`-only todo & `start_at`-shift duration rules as `edit_occurrence_single`) + `payload` overrides, validating via `_validate_temporal_fields`.
       - Computes child recurrence: if `payload` explicitly supplied a new `recurrence`, validate and use it; otherwise if `child_rule.freq == "WEEKLY"` and `child_rule.byday` is non-empty and the edited occurrence moved to a different weekday (`new_weekday != old_weekday`), replace `old_weekday` with `new_weekday` in `child_rule.byday` (deduplicated) so `recurrence.py`'s `WEEKLY;BYDAY` loop never skips the new `d0`. Emit `rrule=child_rule.to_rrule()`, `rdate=after_rdates or None`, `exdate=after_exdates or None`, `timezone=rec.timezone`.
       - Builds child metadata (stripping transient view keys) with `"recurrence_split_from": item_id` and `"recurrence_split_at": normalized_occurrence_start`.
       - Inserts the new recurring series atomically via `self.db.create_item_in_tx(conn, ..., copied_from_item_id=item_id, recurrence=child_rec_payload, timestamp=now)`.
       - Returns `_item_row_to_response_in_tx(conn, created)`.

### 2.4 Scope Service Capability & Routing (`Calendar_Interop/calendar_scope_service.py`)

**Audit Fix #5:**
- **Do NOT alter `get_capabilities(mode="server")` return value** (remains `[]` when healthy; preserves all existing tests).
- Add dedicated helper methods to `CalendarScopeService`:
  - `supports_occurrence_exceptions(self, mode: CalendarBackend | str | None = None) -> bool`: returns `True` iff normalized mode is `CalendarBackend.LOCAL` and `self.local_service is not None`; returns `False` for `CalendarBackend.SERVER`.
  - `occurrence_exception_capability(self, mode: CalendarBackend | str | None = None) -> dict[str, Any]`: returns a structured capability dict (`operation_id="calendar.occurrences.exceptions.server"`, `source="server"|"local"`, `supported=bool`, `reason_code="capability_missing"` when unsupported, clear `user_message`).
- Add explicit routing methods matching `CalendarScopeService.get_item`:
  - `async def cancel_occurrence(self, item_id: int, occurrence_start: str, *, mode: CalendarBackend | str | None = None) -> Any`
  - `async def edit_occurrence_single(self, item_id: int, occurrence_start: str, payload: Any, *, mode: CalendarBackend | str | None = None) -> Any`
  - `async def edit_occurrence_following(self, item_id: int, occurrence_start: str, payload: Any, *, mode: CalendarBackend | str | None = None) -> Any`
  - Each enforces `self._source_action_id("calendar.items.update.server", normalized_mode)`, delegates to `self._require_service(CalendarBackend.LOCAL)` in local mode, and raises `CalendarError("Server Calendar backend does not support per-occurrence recurrence exceptions; edit or delete the entire series instead.")` in server mode.

---

## 3. Pure View Models (`UI/Calendar/calendar_models.py`)

Zero Textual imports. Update `CalendarViewMode`:
```python
CalendarViewMode = Literal["agenda", "week", "month", "day", "free_busy", "sync"]
```

Add pure data structures and builders, backed by an internal multi-day span helper (`_expand_item_days_in_range`) that respects RFC 5545 half-open `[start_date, end_date)` all-day semantics (matching `recurrence.py::all_day_overlaps_window`, where `end_at=None` or `end_at <= start_at` means 1 day) and expands cross-midnight / multi-day timed events across every civil day they cover in `tz_name`:

1. **Month view builders:**
   - `month_grid_bounds(anchor: date) -> tuple[date, date]`:
     - First day of `anchor`'s month backed up to Monday (`first - timedelta(days=first.weekday())`).
     - Last day of `anchor`'s month extended forward to Sunday (`last + timedelta(days=6 - last.weekday())`).
     - Always 28, 35, or 42 days (4–6 complete Mon–Sun rows; well below `MAX_QUERY_WINDOW_DAYS = 90`).
   - `shift_month(anchor: date, delta_months: int) -> date`:
     - Clamps day to `calendar.monthrange(year, month)[1]` (e.g., Jan 31 + 1 month → Feb 28/29).
   - `@dataclass(frozen=True, slots=True) class MonthDayCell`:
     - `day: date`, `in_month: bool`, `is_today: bool`, `items: tuple[CalendarViewItemResponse, ...]`
   - `build_month_grid(anchor: date, items: Sequence[CalendarViewItemResponse], tz_name: str, *, today: date | None = None) -> list[list[MonthDayCell]]`:
     - Expands multi-day all-day and timed items across every covered civil day within `[grid_start, grid_end]` and returns `4..6` weeks of 7 `MonthDayCell`s.

2. **Day schedule builders:**
   - `@dataclass(frozen=True, slots=True) class DayScheduleSlot`:
     - `kind: Literal["item", "free"]`
     - `start_time: str` (e.g. `"09:00"`)
     - `end_time: str | None` (e.g. `"10:00"`)
     - `duration_minutes: int | None`
     - `item: CalendarViewItemResponse | None = None`
   - `@dataclass(frozen=True, slots=True) class DaySchedule`:
     - `day: date`
     - `all_day_items: tuple[CalendarViewItemResponse, ...]`
     - `slots: tuple[DayScheduleSlot, ...]`
   - `build_day_schedule(day: date, items: Sequence[CalendarViewItemResponse], tz_name: str, *, work_start_hour: int = 8, work_end_hour: int = 20) -> DaySchedule`:
     - Extracts items falling on `day` (including multi-day timed items spanning `day`, clamped to `[day 00:00, day 24:00)` in `tz_name`).
     - Separates `all_day` items into `all_day_items`.
     - Sorts timed items chronologically; ignores `status in {"cancelled", "canceled"}` when computing free-gap cursors (cancelled items still display in the schedule so users can inspect them, without blocking free time).
     - Emits explicit `"free"` slots for gaps `>= 15` minutes between `work_start_hour:00` and `work_end_hour:00` (using UTC elapsed minutes across DST transitions so spring-forward / fall-back durations are exact).

3. **Free-busy availability builders:**
   - `@dataclass(frozen=True, slots=True) class BusyInterval`:
     - `start_dt: datetime` (in `tz_name`), `end_dt: datetime` (in `tz_name`), `items: tuple[CalendarViewItemResponse, ...]`, `out_of_hours: bool`
   - `@dataclass(frozen=True, slots=True) class FreeInterval`:
     - `start_dt: datetime`, `end_dt: datetime`, `duration_minutes: int`
   - `@dataclass(frozen=True, slots=True) class FreeBusyDaySummary`:
     - `day: date`
     - `all_day_busy: tuple[CalendarViewItemResponse, ...]`
     - `busy_intervals: tuple[BusyInterval, ...]`
     - `free_intervals: tuple[FreeInterval, ...]`
     - `total_busy_minutes: int`
     - `total_free_minutes: int`
   - `build_free_busy_week(week_start: date, items: Sequence[CalendarViewItemResponse], tz_name: str, *, work_start_hour: int = 8, work_end_hour: int = 20) -> list[FreeBusyDaySummary]`:
     - Evaluates 7 days `[week_start .. week_start + 6]`.
     - Excludes `status.lower() in {"cancelled", "canceled"}` and untimed `todo`s (todos with only `due_at` and no `start_at`/`end_at` do not claim a busy interval).
     - Timed events without `end_at` default to a 30-minute busy block (clamped to day end).
     - Merges overlapping/adjacent timed intervals per day in UTC before projecting back to `tz_name` (DST-safe!).
     - Marks intervals outside `[work_start_hour, work_end_hour]` with `out_of_hours=True` so evening/early-morning meetings remain visible.
     - Computes `free_intervals` as the complement of merged busy intervals within `[work_start_hour, work_end_hour]` (if an `all_day` non-cancelled event covers the day, still lists `all_day_busy` prominently and computes timed free windows alongside an all-day busy indicator).

---

## 4. UI Design, Modals, Layout & Keybindings

### 4.1 Occurrence Scope Modal & `CalendarItemModal` Updates (`UI/Calendar/calendar_modals.py`)

1. **`CalendarOccurrenceScopeModal(_CalendarSafeModal[str | None])`**
   - Subclasses `_CalendarSafeModal[str | None]` (preserving `SAFE_MODAL_CONTENT`, backdrop click dismissal, `dismiss_safe_once`, and `confirm_quit_screens` parity with all other Calendar modals).
   - Reusable modal for recurring occurrence edits and deletes:
     - `mode: Literal["edit", "delete"]`
     - `item_title: str`
     - `occurrence_label: str` (formatted occurrence date/time)
   - In `"edit"` mode:
     - Buttons / options:
       - `This occurrence only` (`#calendar-scope-single` → dismisses `"single"`)
       - `This and following` (`#calendar-scope-following` → dismisses `"following"`)
       - `Entire series` (`#calendar-scope-series` → dismisses `"series"`)
       - `Cancel` (`#calendar-scope-cancel` → dismisses `None`)
   - In `"delete"` mode:
     - Buttons / options:
       - `Cancel this occurrence` (`#calendar-scope-single` → dismisses `"single"`)
       - `Delete entire series` (`#calendar-scope-series` → dismisses `"series"`)
       - `Cancel` (`#calendar-scope-cancel` → dismisses `None`)
   - Supports `Escape` to dismiss `None` and single-key shortcuts (`1`/`2`/`3` or arrow/Tab navigation) inside the modal.

2. **`CalendarItemModal` `edit_scope` parameter (**Audit Fix #3**):**
   - Signature preserves full backwards compatibility:
     ```python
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
     ```
   - **Backwards compatibility guarantee:** When constructed directly as `CalendarItemModal(calendars=[cal], editing_item=occurrence)` (existing test `Tests/UI/test_calendar_modals_and_sync.py:96-134`), `edit_scope` defaults to `"series"`, keeping `self._occurrence_locked = is_occurrence_edit_locked(editing_item)` (`True`), disabling `kind`/`start_at`/`end_at`/`due_at`/`all_day`, and showing `#calendar-item-occurrence-banner`.
   - When `edit_scope == "single"`:
     - `self._occurrence_locked = False` (unlocks `kind`, `start_at`, `end_at`, `due_at`, `all_day`).
     - Heading: `"Edit Single Occurrence"`.
     - Banner (`#calendar-item-occurrence-banner`): explains changes detach this occurrence from the recurring series.
     - Prefills `start_at`, `end_at`, and `due_at` from the clicked occurrence's own `item.start_at`, `item.end_at`, `item.due_at` (NOT `metadata["item_start_at"]` / `metadata["item_due_at"]`).
     - Omits/hides the `RRULE` input (a single detached occurrence is non-recurring).
   - When `edit_scope == "following"`:
     - `self._occurrence_locked = False` (unlocks `kind`, `start_at`, `end_at`, `due_at`, `all_day`).
     - Heading: `"Edit This and Following Occurrences"`.
     - Banner (`#calendar-item-occurrence-banner`): explains changes split the recurring series starting at this occurrence.
     - Prefills `start_at`, `end_at`, `due_at` from the clicked occurrence's own values (`item.start_at`, `item.end_at`, `item.due_at`), handling recurring `todo` occurrences anchored on `due_at` cleanly.
     - Renders `#calendar-item-rrule` (optional `RRULE` override; blank preserves the split rule); `_read_current_fields()` reads `#calendar-item-rrule` when `edit_scope == "following"` and `_save_edit()` sets `recurrence=CalendarRecurrenceRequest(rrule=fields["rrule"], timezone=...)` on the returned `CalendarItemUpdateRequest` when non-empty.
   - When `edit_scope == "series"` and `capability_notice` is provided (server mode):
     - Appends/displays `capability_notice` inside `#calendar-item-occurrence-banner` so the user clearly understands why per-occurrence editing is unavailable on the connected server.

### 4.2 Lazy Extended Views Module (`UI/Calendar/calendar_extended_views.py`)

New lazily-imported module (zero top-level import from `calendar_screen.py`, zero `set_interval` timers):

- **`CalendarMonthView(VerticalScroll)`**:
  - Reactive/stateful `anchor_date`, `focused_day`, `selected_item_id`, `timezone`, `weeks: list[list[MonthDayCell]]`.
  - Renders Mon–Sun weekday header row + 4–6 week rows of 7 `.calendar-month-cell` boxes.
  - Highlights `.calendar-month-cell.calendar-selected` on `focused_day`, `.calendar-month-cell-muted` for out-of-month spillover days, `.calendar-month-cell-today` for today.
  - Each cell shows day number, compact item count badge if `> 0`, and up to 2 truncated item titles (or compact count at narrow width).
  - Below the grid, renders a compact focused-day item list (`#calendar-month-day-list`) so `j`/`k` navigates individual items on `focused_day` and displays the active item in `CalendarItemInspector`.
  - Clicking a cell focuses that day (posting a widget message to update screen selection); clicking an item selects it; double-click or `Enter` drills into Day view on `focused_day`.

- **`CalendarDayView(VerticalScroll)`**:
  - Renders a clear date heading (`YYYY-MM-DD · Weekday (TZ)`), an All-day strip (`#calendar-day-all-day`) when all-day items exist, and a chronological vertical schedule of selectable item rows (`.calendar-day-item`) and non-selectable free gap rows (`.calendar-day-free-gap`, e.g., `08:00-09:00 · Free (60m)`).
  - `j`/`k` cycles selectable items (all-day + timed items); clicking selects and updates `CalendarItemInspector`.

- **`CalendarFreeBusyView(VerticalScroll)`**:
  - Renders a 7-day availability summary (`Mon..Sun`) with each day card (`.calendar-freebusy-day`, highlighted with `.calendar-selected` on the focused day) displaying:
    - Day header + busy/free totals (e.g. `Mon 12-21 · Busy 2h 00m · Free 10h 00m`).
    - All-day busy badges if present.
    - Compact busy blocks (`.calendar-freebusy-busy`, selectable via `j`/`k` to inspect the underlying item) with `[Out of hours]` marker when outside `08:00–20:00`.
    - Free windows (`.calendar-freebusy-free`, e.g. `Free 08:00-09:30 (90m), 11:00-14:00 (3h)`).

### 4.3 Two-Row `80x24`-Safe Header & `$ds-*` Styling (**Audit Fix #4**)

Update `compose_content` in `UI/Calendar/calendar_screen_view.py` and `tldw_chatbook/css/features/_calendar.tcss`:

- Change `#calendar-header` from a single overflowing `Horizontal` to a `Vertical` (`#calendar-header`, `height: auto`) containing two compact 1-line `Horizontal` rows sized explicitly against `\$ds-control-action-min-width: 6` and `\$ds-space-inline: 1` (`76` usable columns inside inset padding at 80 cols):
  1. `#calendar-header-top`: `Calendar` title (`#calendar-header-title`), source badge (`#calendar-source-badge`), `#calendar-range-label` (`w-fill`, ≥30 cols), plus right-aligned action buttons `Source` (`#calendar-btn-source`, hidden when unconfigured), `+ Item` (`#calendar-btn-new-item`), and `Refresh` (`#calendar-btn-refresh`) (`28` cols).
  2. `#calendar-header-views`: view buttons (`Agenda`, `Week`, `Month`, `Day`, `Free`, `Sync` — ids `#calendar-btn-agenda`, `#calendar-btn-week`, `#calendar-btn-month`, `#calendar-btn-day`, `#calendar-btn-free-busy`, `#calendar-btn-sync`) plus window navigation buttons (`<`, `Today`, `>`) (`67` cols ≤ `76` cols, leaving 9 cols of headroom).
- Every button fits inside `80x24` with zero clipping while keeping the header strictly 2 compact lines tall (verified by a dedicated `80x24` Textual Pilot layout test).
- All new CSS classes in `tldw_chatbook/css/features/_calendar.tcss` use the `calendar-` prefix and `$ds-*` tokens exclusively (zero hex literals), and `python tldw_chatbook/css/build_css.py` regenerates `screen_feature_calendar.tcss`.

### 4.4 Keybindings & Navigation Semantics (**Audit Fix #6**)

- **View switching (preserving `3` = Sync):**
  - `1` → `set_view('agenda')`
  - `2` → `set_view('week')`
  - `3` → `set_view('sync')`
  - `4` → `set_view('month')`
  - `5` → `set_view('day')`
  - `6` → `set_view('free_busy')`
  - Footer spec: `("1-6", "view", "set_view")` (plus `("enter", "open day", "drill_into_day")` shown dynamically when in Month view via `check_action`).
- **Month drill-down (`Enter`) & unified `_ITEM_VIEW_MODES`:**
  - Define `_ITEM_VIEW_MODES: frozenset[str] = frozenset({"agenda", "week", "month", "day", "free_busy"})` and use it across all action-gating, toolbar-enabling, filter-rail, inspector, and mutation sites so all 5 item views behave consistently.
  - `Binding("enter", "drill_into_day", "Open day", show=False)` on `CalendarScreen`.
  - `check_action`: returns `False` whenever `screen._view_mode != "month"` or `screen._route_disabled` or focus is on an `Input`, `Button`, `Select`, or `Checkbox` (`"drill_into_day"` is also listed in `_INPUT_BLOCKED_ACTIONS`).
  - Action `drill_into_day`: sets `screen._anchor_date = focused_day`, switches `screen._view_mode = "day"`, and refreshes the view.
  - `open_new_item_flow` seeds `default_date` from the focused day across Week (`active_day_index`), Month (`_anchor_date`), Day (`_anchor_date`), and Free-busy (`active_day`).
  - After `edit_occurrence_single` and `edit_occurrence_following`, set `screen._reselect_calendar_item_id = created.id` so the newly detached occurrence or split series is selected immediately after refresh.
- **Window navigation (`[` / `]`):**
  - `agenda`: ±7 days
  - `week` / `free_busy`: ±7 days
  - `month`: `shift_month(screen._anchor_date, ±1)`
  - `day`: ±1 day
- **Day focus (`h` / `l`, `left` / `right`):**
  - `week`: moves active day column within the 7-day strip (existing).
  - `month`: shifts `screen._anchor_date` by ±1 day; if crossing a month boundary, reloads the new month grid, otherwise updates focused day + focused-day item list immediately without reloading.
  - `free_busy`: moves focused day within the 7-day availability view (`0..6`).
  - `day`: shifts `screen._anchor_date` by ±1 day and reloads.
- **Snapshot fetching (`calendar_screen_ops.py`):**
  - `agenda`: `[week_start, week_start + 14d)` via `scope.get_agenda`
  - `week`: `scope.get_week(week_start)`
  - `month`: `[grid_start, grid_end + 1d)` via `scope.get_agenda`
  - `day`: `[anchor_date, anchor_date + 1d)` via `scope.get_agenda`
  - `free_busy`: `[week_start, week_start + 7d)` via `scope.get_agenda`
  - `sync`: existing CalDAV sync fetch
- **State persistence (`calendar_screen_runtime.py`):**
  - `restore_state` accepts all 6 view modes `{"agenda", "week", "month", "day", "free_busy", "sync"}`.

---

## 5. Edit & Delete Flow Matrix

| Selected item | Active mode | Action `e` (Edit) | Action `d` (Delete) |
|---|---|---|---|
| Non-recurring mutable `tldw` item | `local` or `server` | Direct `CalendarItemModal` (all fields editable) → `update_item` | Direct `ConfirmationDialog` → `delete_item` |
| Recurring occurrence (`occurrence_index is not None`), mutable `tldw` item | `local` (`supports_occurrence_exceptions() == True`) | Opens `CalendarOccurrenceScopeModal(mode="edit")` → `"single"` opens unlocked `CalendarItemModal(edit_scope="single")` → `edit_occurrence_single`; `"following"` opens unlocked `CalendarItemModal(edit_scope="following")` → `edit_occurrence_following`; `"series"` opens locked `CalendarItemModal(edit_scope="series")` → `update_item` | Opens `CalendarOccurrenceScopeModal(mode="delete")` → `"single"` calls `cancel_occurrence`; `"series"` calls `delete_item` |
| Recurring occurrence (`occurrence_index is not None`), mutable `tldw` item | `server` (`supports_occurrence_exceptions() == False`) | Skips scope modal; opens series-locked `CalendarItemModal(edit_scope="series", capability_notice=...)` explaining server supports series-level edits only → `update_item` | Opens `ConfirmationDialog` explicitly stating `"Delete entire recurring series '<title>'? (Connected server does not support cancelling a single occurrence.)"` → `delete_item` |
| Provider-owned / Scheduled projection item | `local` or `server` | Read-only (disabled; `y` Copy local available) | Read-only (disabled) |

For recurring `todo` items where `item.start_at` is `None`, the occurrence start passed to `cancel_occurrence` / `edit_occurrence_single` / `edit_occurrence_following` is `item.start_at or item.due_at`.

---

## 6. Verification & Guardrail Strategy

1. **Recurrence & Storage unit tests (`Tests/Calendar/test_calendar_occurrence_exceptions.py`):**
   - `LocalRecurrenceRule.to_rrule()` canonical round-trip across `DAILY`/`WEEKLY`/`MONTHLY`, `INTERVAL`, `BYDAY`, `WKST`, `COUNT`, `UNTIL` (date & UTC datetime), and fail-closed on `complex_clauses`.
   - `split_rrule_at()` across `COUNT` with prior `EXDATE`s and `RDATE`s, `UNTIL`, `split_start <= anchor_start` whole-series fallback, DST spring-forward and fall-back transitions (`America/New_York`), and `all_day` multi-day events.
   - Atomic `cancel_occurrence` (regular + `RDATE`-sourced + idempotent repeat), `edit_occurrence_single` (master gets `EXDATE`, detached item created with `copied_from_item_id`, metadata, merged tags; rollback on validation error leaves master untouched), `edit_occurrence_following` (master truncated, child series created with exact remaining `COUNT` and partitioned `EXDATE`/`RDATE`, recurring `todo` anchored on `due_at`, rollback on error leaves master untouched).
   - `CalendarScopeService.supports_occurrence_exceptions()` / `occurrence_exception_capability()` and server-mode refusal without breaking `get_capabilities(mode="server") == []`.
2. **View model unit tests (`Tests/UI/test_calendar_extended_views_models.py`):**
   - `month_grid_bounds` (28-day Feb, 35-day, 42-day months), `shift_month` month-end clamping, `build_month_grid`.
   - `build_day_schedule` (all-day strip, chronological sorting, free gaps `>= 15m`, cancelled items not blocking free time, DST spring-forward/fall-back day durations).
   - `build_free_busy_week` (overlapping interval merge, cancelled & untimed todo exclusion, default 30m duration when `end_at` missing, out-of-hours busy markers, DST boundaries).
3. **TUI Pilot & Modal tests (`Tests/UI/test_calendar_extended_views_ui.py`):**
   - Switching `1`→`4` (Month)→`h`/`l`→`Enter` (drills into Day `5`)→`6` (Free-busy)→`3` (Sync)→`2` (Week)→`1` (Agenda).
   - `Enter` on buttons/inputs in Month view and in non-Month views does NOT trigger `drill_into_day`.
   - Local-mode recurring occurrence `e` (`This occurrence only`, `This and following`, `Entire series`) and `d` (`Cancel this occurrence`, `Delete entire series`) end-to-end against real in-memory `LocalCalendarDB`.
   - Server-mode recurring occurrence `e` and `d` degrade honestly via capability gating with explicit user notice and zero crashes.
   - `80x24` narrow-terminal Pilot layout test verifying all header toolbar buttons (`Agenda`, `Week`, `Month`, `Day`, `Free`, `Sync`, `<`, `Today`, `>`, `+ Item`, `Refresh`) stay inside viewport bounds with non-zero size, plus Month/Day/Free-busy render cleanly.
4. **Repository guardrails:**
   - Existing Calendar suites (`test_calendar_recurrence_and_views.py`, `test_calendar_modals_and_sync.py`, `test_calendar_screen.py`, `test_calendar_scope_service.py`, `test_calendar_local_service.py`, `test_calendar_db.py`).
   - Design token governance (`Tests/UI/test_design_token_governance.py`), startup import budget (`Tests/UI/test_startup_import_budget.py`), CSS rebuild (`python tldw_chatbook/css/build_css.py --check` / rebuild), `scripts/check_adr_numbers.py`, `scripts/check_timestamp_writers.py`, `scripts/check_persistent_diagnostic_inventory.py`, `scripts/ruff_gate.py`, and `scripts/mypy_gate.py`.
