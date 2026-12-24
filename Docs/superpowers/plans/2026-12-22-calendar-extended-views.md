# Calendar Extended Views (Month, Day, Free-Busy) & Occurrence Exception Editor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

```text
ADR required: yes
ADR path: backlog/decisions/431-calendar-extended-views-and-occurrence-exceptions.md
Reason: Establishes local EXDATE + detached-item / RRULE-split occurrence-exception persistence on SCHEMA_VERSION=2, explicit server capability gating without altering get_capabilities, client-side Month/Day/Free-busy views over get_agenda, and CalendarScreen's two-row 80x24 header & lazy extended-views boundary (amends ADR-386).
```

**Goal:** Add keyboard-navigable Month (`4`), Day (`5`), and Free-busy (`6`) views to `CalendarScreen` (with `local` and `server` parity), atomic 3-scope recurring occurrence editing and single-occurrence cancellation in `local` mode (`EXDATE` + detached exception item + `RRULE` split, staying on `SCHEMA_VERSION == 2`), and honest server-mode capability gating.

**Architecture:**
- **Backend / Recurrence (`Calendar_Interop/`):** Pure `LocalRecurrenceRule.to_rrule()`, `count_rule_occurrences_before()`, `split_rrule_at()`, and `partition_temporal_list()` in `recurrence.py`; atomic `create_item_in_tx()` and `touch_item_updated_at_in_tx()` in `local_calendar_db.py`; transactional `cancel_occurrence()`, `edit_occurrence_single()`, and `edit_occurrence_following()` in `local_calendar_service.py`; dedicated `supports_occurrence_exceptions()` / `occurrence_exception_capability()` and explicit scope methods in `calendar_scope_service.py` (preserving `get_capabilities(mode="server") == []`).
- **Pure View Models & Modals (`UI/Calendar/`):** Zero-Textual multi-day/DST-safe Month, Day, and Free-busy builders in `calendar_models.py`; `_CalendarSafeModal`-based `CalendarOccurrenceScopeModal` and backwards-compatible `CalendarItemModal(..., edit_scope="series", capability_notice=None)` in `calendar_modals.py`.
- **Lazy Views, Screen Wiring & Design Tokens (`UI/Calendar/` & `css/features/`):** Dedicated lazily-imported `calendar_extended_views.py` (`CalendarMonthView`, `CalendarDayView`, `CalendarFreeBusyView`, zero `set_interval`); unified `_ITEM_VIEW_MODES` and Month-only `Enter` drill-down in `calendar_screen.py`/`calendar_screen_view.py`/`calendar_screen_ops.py`/`calendar_screen_runtime.py`; two-row `80x24`-safe header (`#calendar-header-top` + `#calendar-header-views`) styled exclusively with `$ds-*` tokens in `_calendar.tcss` and rebuilt via `python tldw_chatbook/css/build_css.py`.

**Tech Stack:** Python 3.12+ stdlib (`datetime`, `zoneinfo`, `calendar`, `sqlite3`), Textual 8.x, Pydantic v2, pytest + pytest-asyncio.

**Worktree & Branch:** `.worktrees/calendar-views-exceptions` on `feat/calendar-views-exceptions`.
**Spec:** [2026-12-22-calendar-extended-views-design.md](../specs/2026-12-22-calendar-extended-views-design.md)
**Task:** `TASK-47974` (`backlog/tasks/task-47974 - Calendar Month Day Free-busy views and occurrence exception editor.md`)

---

## File Map

| Task | Files Modified / Created |
|---|---|
| **Task 1** | Modify `tldw_chatbook/Calendar_Interop/recurrence.py`, `tldw_chatbook/Calendar_Interop/local_calendar_db.py`, `tldw_chatbook/Calendar_Interop/local_calendar_service.py`, `tldw_chatbook/Calendar_Interop/calendar_scope_service.py`; Create `Tests/Calendar/test_calendar_occurrence_exceptions.py` |
| **Task 2** | Modify `tldw_chatbook/UI/Calendar/calendar_models.py`, `tldw_chatbook/UI/Calendar/calendar_modals.py`, `Tests/UI/test_calendar_modals_and_sync.py`; Create `Tests/UI/test_calendar_extended_views_models.py` |
| **Task 3** | Create `tldw_chatbook/UI/Calendar/calendar_extended_views.py`, `Tests/UI/test_calendar_extended_views_ui.py`; Modify `tldw_chatbook/UI/Calendar/calendar_screen.py`, `tldw_chatbook/UI/Calendar/calendar_screen_view.py`, `tldw_chatbook/UI/Calendar/calendar_screen_ops.py`, `tldw_chatbook/UI/Calendar/calendar_screen_runtime.py`, `tldw_chatbook/css/features/_calendar.tcss`, rebuilt CSS outputs (`screen_feature_calendar.tcss`, `tldw_cli_modular.tcss`), `backlog/decisions/431-calendar-extended-views-and-occurrence-exceptions.md`, `backlog/tasks/task-47974 - Calendar Month Day Free-busy views and occurrence exception editor.md` |

---

### Task 1: Recurrence Serialization/Splitting, Atomic DB Helpers, Local Occurrence Exceptions & Scope Capability Gating

**Files:**
- Modify: `tldw_chatbook/Calendar_Interop/recurrence.py`
- Modify: `tldw_chatbook/Calendar_Interop/local_calendar_db.py`
- Modify: `tldw_chatbook/Calendar_Interop/local_calendar_service.py`
- Modify: `tldw_chatbook/Calendar_Interop/calendar_scope_service.py`
- Create: `Tests/Calendar/test_calendar_occurrence_exceptions.py`

- [ ] **Step 1: Write failing unit & integration tests in `Tests/Calendar/test_calendar_occurrence_exceptions.py`**

Cover all of the following before touching production code:
1. `LocalRecurrenceRule.to_rrule()` canonical formatting and `from_rrule(..., strict=True)` round-trip across:
   - `DAILY`, `WEEKLY` (with `BYDAY`, `WKST`), `MONTHLY`, `INTERVAL > 1`
   - `COUNT`, `UNTIL` (both `date` and UTC-normalized `datetime`)
   - Rejects non-empty `complex_clauses` and simultaneous `count` + `until` with `CalendarValidationError`.
2. `split_rrule_at()` and `partition_temporal_list()`:
   - `COUNT=5` split at 3rd occurrence → parent has `UNTIL` strictly before split (no `COUNT`), child has `COUNT=3`; works accurately even when an earlier occurrence was excluded via `EXDATE` AND an `RDATE` occurred before the split (proving `consumed_before_split` is computed from the rule, not `count - occ_index`).
   - `UNTIL` rule split preserves original `UNTIL` on child and truncates parent strictly before split.
   - `split_start <= anchor_start` returns `(None, rule)` (whole-series signal; never emits `UNTIL < d0`).
   - DST spring-forward and fall-back transitions (`America/New_York`, e.g., `2026-03-08` and `2026-11-01`) keep wall-clock alignment and exact `UNTIL` cutoffs.
   - All-day multi-day events compute `parent_until = split_date - timedelta(days=1)`.
   - `complex_clauses` raises `CalendarValidationError`.
   - `partition_temporal_list(..., exclude_equal_from_after=True)` keeps earlier `EXDATE`s on parent, drops `split_start` from child, and moves future `EXDATE`s to child.
3. `LocalCalendarService.cancel_occurrence`:
   - Appends normalized `EXDATE` (`YYYY-MM-DD` for all-day, UTC ISO for timed), bumps `master.updated_at`, hides that single occurrence in `get_agenda`, keeps sibling occurrences intact.
   - Idempotent on repeated cancellation of the same occurrence.
   - Cancelling an `RDATE`-sourced occurrence removes it from `rdate` as well as adding to `exdate` so it cannot reappear.
   - Rejects non-recurring items and provider-owned items (`CalendarValidationError` / `CalendarReadOnlyError`).
4. `LocalCalendarService.edit_occurrence_single`:
   - Atomically adds `EXDATE` to master (bumping `master.updated_at`) and creates a detached non-recurring item with `copied_from_item_id == master.id` and `metadata["recurrence_exception_of"] == master.id`, `metadata["recurrence_original_start"] == ...`, plus merged local tags (including actor tag overlays).
   - Sparse title-only patch anchors the detached item at `occurrence_start` (+ master's duration for `end_at`), NOT `master.start_at`.
   - Moving `start_at` without providing `end_at` auto-shifts `end_at` by the master's duration.
   - Recurring `due_at`-only `todo` preserves `start_at=None` and anchors `due_at` on `occurrence_start`.
   - Atomicity: if validation fails (e.g. invalid `end_at < start_at` or invalid timezone), the DB rolls back and master's `exdate` is untouched.
5. `LocalCalendarService.edit_occurrence_following`:
   - Splits `DAILY`/`WEEKLY`/`MONTHLY` series atomically: master truncated to `UNTIL` before split (bumping `master.updated_at`), new recurring series created with `copied_from_item_id == master.id`, `metadata["recurrence_split_from"] == master.id`, exact remaining `COUNT` / preserved `UNTIL`, and partitioned `exdate`/`rdate`.
   - `WEEKLY;BYDAY=MO,WE` split where the user moves the Wednesday occurrence to Thursday without passing a custom `RRULE` updates `child_rule.byday` so the edited Thursday occurrence appears in `get_agenda` (never vanishes).
   - `split_start <= anchor_start` updates the master series in place without creating a second item.
   - `RDATE`-only recurrence (`rrule is None`) raises `CalendarValidationError`.
   - Atomicity: validation error rolls back master `RRULE` truncation cleanly.
6. `CalendarScopeService`:
   - `supports_occurrence_exceptions(mode="local")` is `True` (when `local_service` present) and `False` for `mode="server"`.
   - `occurrence_exception_capability(mode="server")` returns structured dict with `supported=False`, `reason_code="capability_missing"`.
   - `get_capabilities(mode="server")` stays `[]` when healthy (backwards-compatible!).
   - `cancel_occurrence`, `edit_occurrence_single`, `edit_occurrence_following` enforce `calendar.items.update.{local|server}` policy, delegate in `local` mode, and raise `CalendarError` in `server` mode.

- [ ] **Step 2: Run the new test file to confirm it fails (Red)**

Run:
```bash
.venv/bin/pytest Tests/Calendar/test_calendar_occurrence_exceptions.py -q
```
Expected: FAIL (`AttributeError` / `ImportError` for missing `to_rrule`, `split_rrule_at`, `cancel_occurrence`, etc.).

- [ ] **Step 3: Implement `to_rrule`, `count_rule_occurrences_before`, `split_rrule_at`, and `partition_temporal_list` in `tldw_chatbook/Calendar_Interop/recurrence.py`**

Implementation rules:
- `LocalRecurrenceRule.to_rrule(self) -> str`:
  - Reject `self.complex_clauses` and `count is not None and until is not None` with `CalendarValidationError`.
  - Format `UNTIL` as `until.isoformat()` for pure `date` (not `datetime`), or `until.astimezone(timezone.utc).isoformat()` for aware `datetime` (naive `datetime` treated as UTC).
  - Omit `INTERVAL=1` and `WKST=MO`; emit `BYDAY` joined by `,`.
- `count_rule_occurrences_before(rule, *, anchor_start, split_start, all_day, tz, civil_tz) -> int`:
  - Reuse the exact same `DAILY`, `MONTHLY` (clamping `min(d0.day, monthrange)`), and `WEEKLY` (`wkst` + `week_offsets`, `w == 0 and cand_date < d0` skip) progression as `_expand_rrule_dates`, counting every rule-generated occurrence strictly before `split_start` (`cand_date < split_date` for `all_day`, `cand_utc < split_utc` for timed), capped at `rule.count` if present and stopping at `rule.until`.
- `split_rrule_at(rule, *, anchor_start, split_start, all_day, tz, civil_tz) -> tuple[LocalRecurrenceRule | None, LocalRecurrenceRule]`:
  - Reject `rule.complex_clauses` with `CalendarValidationError`.
  - Normalize `anchor_start` and `split_start` to civil `date` (when `all_day`) or aware UTC `datetime` (when timed).
  - If `split <= anchor`: return `(None, rule)`.
  - Compute `parent_until` (`split_date - timedelta(days=1)` for `all_day`; `(split_utc - timedelta(seconds=1)).astimezone(timezone.utc)` for timed).
  - Compute `child_count = max(1, rule.count - consumed)` when `rule.count is not None` else `None`.
  - Return `(parent_rule, child_rule)`.
- `partition_temporal_list(values, *, split_start, all_day, tz, civil_tz, exclude_equal_from_after=False) -> tuple[list[str], list[str]]`:
  - Compare each temporal entry in `values` against `split_start` (civil `date` for `all_day`, UTC instant for timed) and partition into `(before, at_or_after)`.

- [ ] **Step 4: Add `create_item_in_tx` and `touch_item_updated_at_in_tx` in `tldw_chatbook/Calendar_Interop/local_calendar_db.py`**

- Extract the body of `create_item` (after `with self.transaction() as conn:`) into `create_item_in_tx(self, conn: sqlite3.Connection, ..., timestamp: str | None = None) -> CalendarItemRow`.
- Have `create_item(...)` open `with self.transaction() as conn:` and call `self.create_item_in_tx(conn, ...)`.
- Add `touch_item_updated_at_in_tx(self, conn: sqlite3.Connection, item_id: int, *, timestamp: str | None = None) -> CalendarItemRow`: executes `UPDATE calendar_items SET updated_at = ? WHERE id = ? AND deleted_at IS NULL` and returns `_row_to_item(self._require_item(conn, item_id))`.
- Keep `SCHEMA_VERSION = 2` untouched.

- [ ] **Step 5: Implement `cancel_occurrence`, `edit_occurrence_single`, and `edit_occurrence_following` in `tldw_chatbook/Calendar_Interop/local_calendar_service.py`**

- Keep all master + child writes inside one `with self.db.transaction() as conn:`.
- Reuse `_resolve_recurrence_tz_name` / `_merge_tags` / `_validate_temporal_fields` / `_validate_recurrence_request`.
- Handle:
  - Normalized occurrence key (`YYYY-MM-DD` for `all_day`, UTC ISO for timed).
  - `RDATE` cleanup on `cancel_occurrence` and `edit_occurrence_single`.
  - Sparse patch defaulting from `occurrence_start` + master duration (including `start_at`-only move shifting `end_at`, and `due_at`-only recurring `todo` keeping `start_at=None`).
  - `WEEKLY;BYDAY` weekday substitution when moving split occurrence to a new weekday without a custom `RRULE`.
  - Stripping transient view keys (`item_start_at`, `item_due_at`) from copied metadata.
  - Calling `self.db.touch_item_updated_at_in_tx(conn, item_id, timestamp=now)` on every master recurrence mutation.
  - Rejecting `RDATE`-only recurrence (`rec.rrule is None`) in `edit_occurrence_following` with `CalendarValidationError`.

- [ ] **Step 6: Add `supports_occurrence_exceptions`, `occurrence_exception_capability`, and scope exception methods to `tldw_chatbook/Calendar_Interop/calendar_scope_service.py`**

- Keep `get_capabilities(mode="server")` untouched (still returns `[]` when healthy).
- Add `supports_occurrence_exceptions(self, mode=None) -> bool` and `occurrence_exception_capability(self, mode=None) -> dict[str, Any]`.
- Add `cancel_occurrence`, `edit_occurrence_single`, and `edit_occurrence_following` (matching `get_item`'s policy-enforced local-only pattern).

- [ ] **Step 7: Run Task 1 test suite & commit (Green)**

Run:
```bash
.venv/bin/pytest Tests/Calendar/test_calendar_occurrence_exceptions.py Tests/Calendar/test_calendar_recurrence_and_views.py Tests/Calendar/test_calendar_scope_service.py Tests/Calendar/test_calendar_local_service.py Tests/Calendar/test_calendar_db.py -q
```
Expected: All PASS. Commit Task 1 with explicit `git add`.

---

### Task 2: Pure Month/Day/Free-Busy View Models (Multi-Day & DST-Safe) + Occurrence Scope Modal & `CalendarItemModal` `edit_scope`

**Files:**
- Modify: `tldw_chatbook/UI/Calendar/calendar_models.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_modals.py`
- Create: `Tests/UI/test_calendar_extended_views_models.py`
- Modify: `Tests/UI/test_calendar_modals_and_sync.py`

- [ ] **Step 1: Write failing pure view-model tests (`Tests/UI/test_calendar_extended_views_models.py`) and modal tests (`Tests/UI/test_calendar_modals_and_sync.py`)**

Cover in `test_calendar_extended_views_models.py`:
1. `month_grid_bounds`: 28-day Feb (e.g., `2027-02-01` Mon..`2027-02-28` Sun), 35-day month, 42-day month (`2026-08-01` Sat..`2026-08-31` Mon); `shift_month` clamping `2026-01-31 + 1` → `2026-02-28` and `2028-01-31 + 1` → `2028-02-29` and backward across year boundaries.
2. `build_month_grid`:
   - Multi-day all-day event (`start_at="2026-12-21"`, `end_at="2026-12-24"`) appears on Dec 21, 22, 23 and NOT Dec 24 (half-open `[start, end)` matching `recurrence.py`).
   - Single-day all-day event with `end_at=None` or `end_at == start_at` appears on `start_at` only.
   - Cross-midnight timed event (`2026-12-21T22:00:00+00:00` to `2026-12-22T02:00:00+00:00`) appears on both Dec 21 and Dec 22.
   - Spillover cells have `in_month=False`; `today` cell has `is_today=True`.
3. `build_day_schedule`:
   - All-day strip separated from timed slots.
   - Free gaps `>= 15` minutes emitted across `08:00–20:00`; tiny gaps `< 15` minutes omitted.
   - Cancelled timed event still appears in schedule for inspection, does NOT block free-gap calculation.
   - DST spring-forward (`2026-03-08`, `America/New_York`) and fall-back (`2026-11-01`, `America/New_York`) compute exact elapsed UTC minutes.
4. `build_free_busy_week`:
   - 7 ordered `FreeBusyDaySummary` entries.
   - Overlapping & adjacent busy intervals merge cleanly in UTC; cancelled events and untimed `todo`s (with only `due_at`) are excluded from busy blocks.
   - Timed event with `end_at=None` defaults to a 30-minute busy block (clamped to day end).
   - Evening/early-morning meetings (e.g. `06:30–07:30`, `20:30–21:30`) surface with `out_of_hours=True` while `free_intervals` covers `[08:00, 20:00]`.
   - Multi-day all-day busy event marks every covered day's `all_day_busy`.
   - DST transitions preserve exact `total_busy_minutes` and `total_free_minutes`.
   - Zero Textual imports in `calendar_models.py` (assert `"textual"` not imported).

Cover in `Tests/UI/test_calendar_modals_and_sync.py`:
1. `CalendarOccurrenceScopeModal(mode="edit")` returns `"single"`, `"following"`, `"series"`, or `None` on Cancel / Escape / backdrop click; `CalendarOccurrenceScopeModal(mode="delete")` returns `"single"`, `"series"`, or `None`; subclasses `_CalendarSafeModal`.
2. `CalendarItemModal(..., edit_scope="single")`:
   - Unlocks `kind`, `start_at`, `end_at`, `due_at`, `all_day`; prefills from clicked occurrence (`item.start_at`/`item.end_at`/`item.due_at`, NOT `metadata["item_start_at"]`); omits `#calendar-item-rrule`; emits updated temporal fields in `CalendarItemUpdateRequest`.
3. `CalendarItemModal(..., edit_scope="following")`:
   - Unlocks fields, prefills from clicked occurrence (including `due_at`-only recurring `todo`), renders `#calendar-item-rrule`, and includes `CalendarRecurrenceRequest` in patch when `RRULE` is entered.
4. `CalendarItemModal(..., edit_scope="series", capability_notice="Server notice...")`:
   - Preserves locked series behavior and displays `capability_notice` in `#calendar-item-occurrence-banner`.

- [ ] **Step 2: Run Task 2 tests to confirm they fail (Red)**

Run:
```bash
.venv/bin/pytest Tests/UI/test_calendar_extended_views_models.py Tests/UI/test_calendar_modals_and_sync.py -q
```
Expected: FAIL on the newly added tests (all existing tests in `test_calendar_modals_and_sync.py` still pass).

- [ ] **Step 3: Implement Month/Day/Free-busy models in `tldw_chatbook/UI/Calendar/calendar_models.py`**

- Update `CalendarViewMode = Literal["agenda", "week", "month", "day", "free_busy", "sync"]`.
- Keep zero Textual imports.
- Add `_expand_item_days_in_range(...)` supporting RFC 5545 half-open `[start_date, end_date)` all-day spans and cross-midnight timed intervals clamped to `[range_start, range_end]`.
- Implement `month_grid_bounds`, `shift_month`, `MonthDayCell`, `build_month_grid`, `DayScheduleSlot`, `DaySchedule`, `build_day_schedule`, `BusyInterval`, `FreeInterval`, `FreeBusyDaySummary`, and `build_free_busy_week`.

- [ ] **Step 4: Implement `CalendarOccurrenceScopeModal` and `CalendarItemModal` `edit_scope` in `tldw_chatbook/UI/Calendar/calendar_modals.py`**

- Subclass `_CalendarSafeModal[str | None]` for `CalendarOccurrenceScopeModal` with `SAFE_MODAL_CONTENT = "#calendar-scope-modal"`, Escape dismissal, and clean single-key shortcuts (`1`/`2`/`3`) alongside button clicks.
- Update `CalendarItemModal.__init__`, `_build_initial_values`, `compose`, `_read_current_fields`, and `_save_edit`:
  - Default `edit_scope: Literal["series", "single", "following"] = "series"` and `capability_notice: str | None = None`.
  - `self._occurrence_locked = is_occurrence_edit_locked(editing_item) if (editing_item is not None and edit_scope == "series") else False`.
  - When `edit_scope in {"single", "following"}`: prefill `start_at`/`due_at` from `item.start_at`/`item.due_at` directly (NOT `metadata["item_start_at"]`/`metadata["item_due_at"]`).
  - Render and read `#calendar-item-rrule` when `self._editing_item is None or self._edit_scope == "following"`; emit `recurrence=CalendarRecurrenceRequest(...)` in `_save_edit` when non-empty on `"following"`.

- [ ] **Step 5: Run Task 2 test suite & commit (Green)**

Run:
```bash
.venv/bin/pytest Tests/UI/test_calendar_extended_views_models.py Tests/UI/test_calendar_modals_and_sync.py -q
```
Expected: All PASS. Commit Task 2 with explicit `git add`.

---

### Task 3: Lazy `calendar_extended_views.py`, `CalendarScreen` Wiring, Two-Row `80x24` Header, `$ds-*` CSS Rebuild, End-to-End TUI Pilot Tests & Guardrails

**Files:**
- Create: `tldw_chatbook/UI/Calendar/calendar_extended_views.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_view.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_ops.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_runtime.py`
- Modify: `tldw_chatbook/css/features/_calendar.tcss` (and rebuild CSS outputs via `python tldw_chatbook/css/build_css.py`)
- Create: `Tests/UI/test_calendar_extended_views_ui.py`
- Modify: `backlog/decisions/431-calendar-extended-views-and-occurrence-exceptions.md`
- Modify: `backlog/tasks/task-47974 - Calendar Month Day Free-busy views and occurrence exception editor.md`

- [ ] **Step 1: Write failing end-to-end TUI Pilot tests in `Tests/UI/test_calendar_extended_views_ui.py`**

Cover:
1. View switching via keys `1`→`4` (Month)→`h`/`l` (focus day)→`Enter` (drills into Day `5` on focused date)→`[`/`]` (±1 day)→`6` (Free-busy, `h`/`l` day focus, `[`/`]` ±7d)→`3` (Sync)→`2` (Week)→`1` (Agenda), plus toolbar buttons `#calendar-btn-month`, `#calendar-btn-day`, `#calendar-btn-free-busy`.
2. `Enter` non-hijack safety: pressing `Enter` when focused on `#calendar-btn-refresh` or filter search `Input` while in Month view does NOT invoke `drill_into_day`, and pressing `Enter` in Agenda/Week/Day/Free-busy does NOT invoke `drill_into_day`.
3. Local-mode recurring occurrence `e` (Edit):
   - Selecting `"single"` detaches occurrence #2, hides original occurrence #2 on master via `EXDATE`, creates detached item with edited time/title, and reselects the new item.
   - Selecting `"following"` splits the recurring series from occurrence #2 onward with updated title/time, preserving earlier occurrences on master and reselecting the new series.
   - Selecting `"series"` opens locked series modal and updates the series title across all occurrences.
4. Local-mode recurring occurrence `d` (Delete):
   - Selecting `"single"` (`Cancel this occurrence`) adds `EXDATE` and removes only that occurrence while sibling occurrences remain visible.
   - Selecting `"series"` (`Delete entire series`) soft-deletes the master series.
5. Server-mode capability gating:
   - Month (`4`), Day (`5`), and Free-busy (`6`) load and render cleanly in `server` mode via `get_agenda`.
   - Pressing `e` on a recurring occurrence in `server` mode skips `CalendarOccurrenceScopeModal`, opens series-locked `CalendarItemModal` with explicit capability notice in `#calendar-item-occurrence-banner`, and saves series-level text edits cleanly.
   - Pressing `d` on a recurring occurrence in `server` mode opens `ConfirmationDialog` clarifying that the entire series will be deleted (no single-occurrence cancel on server).
6. Narrow `80x24` viewport layout test:
   - Mount `CalendarScreen` at `size=(80, 24)` with real compiled CSS (`tldw_cli_modular.tcss` + `screen_feature_calendar.tcss`).
   - Verify every visible header button (`#calendar-btn-agenda`, `#calendar-btn-week`, `#calendar-btn-month`, `#calendar-btn-day`, `#calendar-btn-free-busy`, `#calendar-btn-sync`, `#calendar-btn-prev`, `#calendar-btn-today`, `#calendar-btn-next`, `#calendar-btn-new-item`, `#calendar-btn-refresh`, plus `#calendar-btn-source` when server is configured) has `region.width > 0`, `region.height > 0`, and `region.right <= 80`.
   - Switch through Month (`4`), Day (`5`), and Free-busy (`6`) at `80x24` and assert non-empty rendered content without layout crash.
7. AST guard check: verify `calendar_extended_views.py` has zero `set_interval` calls and `calendar_screen.py` does NOT import `calendar_extended_views` at top level.

- [ ] **Step 2: Run the new UI tests to confirm they fail (Red)**

Run:
```bash
.venv/bin/pytest Tests/UI/test_calendar_extended_views_ui.py -q
```
Expected: FAIL (`NoMatches` / missing module `calendar_extended_views`).

- [ ] **Step 3: Create lazily-imported `tldw_chatbook/UI/Calendar/calendar_extended_views.py`**

Implement:
- Typed messages:
  - `MonthDayFocused(day: date, selected_item_id: str | None)`
  - `MonthDayDrillRequested(day: date)`
  - `FreeBusyDayFocused(day: date, selected_item_id: str | None)`
  - Reuse `ItemSelected` from `calendar_widgets.py` for item selection clicks/moves.
- `CalendarMonthView(VerticalScroll)`:
  - `update_items(anchor_date, items, *, timezone, selected_item_id, today=None)`
  - `move_day(delta_days) -> date` (returns new date so screen knows if month changed)
  - `move_selection(delta, *, emit=True)` (cycles items on `focused_day`)
  - `select_item(item_id, *, emit=False)`
  - Renders Mon–Sun weekday header, 4–6 week rows of 7 clickable `.calendar-month-cell` cards, and `#calendar-month-day-list` showing selectable items for `focused_day`.
- `CalendarDayView(VerticalScroll)`:
  - `update_items(day, items, *, timezone, selected_item_id)`
  - `move_selection(delta, *, emit=True)`
  - `select_item(item_id, *, emit=False)`
  - Renders date heading, All-day strip (`.calendar-day-all-day`) when present, and chronological timed items (`.calendar-day-item`) + explicit free gaps (`.calendar-day-free-gap`).
- `CalendarFreeBusyView(VerticalScroll)`:
  - `update_items(week_start, items, *, timezone, selected_item_id)`
  - `move_day_column(delta, *, emit=True)`
  - `move_selection(delta, *, emit=True)`
  - `select_item(item_id, *, emit=False)`
  - Property `active_day -> date`.
  - Renders 7 `.calendar-freebusy-day` cards with busy/free totals, all-day busy badges, clickable busy blocks (with `[Out of hours]` badge when `out_of_hours=True`), and free windows.
- Zero `set_interval` calls; `markup=False` on all user-sourced text `Static`/`Label` widgets.

- [ ] **Step 4: Wire `CalendarScreen`, `calendar_screen_view.py`, `calendar_screen_ops.py`, and `calendar_screen_runtime.py`**

1. **`calendar_screen.py`**:
   - Zero new top-level imports.
   - Add bindings:
     - `Binding("4", "set_view('month')", "Month")`
     - `Binding("5", "set_view('day')", "Day")`
     - `Binding("6", "set_view('free_busy')", "Free-busy")`
     - `Binding("enter", "drill_into_day", "Open day", show=False)`
   - Update `_CALENDAR_SHORTCUT_SPECS`: `("1-6", "view", "set_view")` and `("enter", "open day", "drill_into_day")`.
   - Add `action_drill_into_day(self) -> None` and `@on(...)` handlers for `MonthDayFocused`, `MonthDayDrillRequested`, `FreeBusyDayFocused` (imported lazily inside handlers or matched cleanly without top-level import — note: Textual `@on` with a class requires the class at class definition time, so instead handle `on_calendar_month_view_...` or dispatch via `def on_descendant_...` or standard Textual `on_<widget>_<message>` naming conventions so `calendar_screen.py` keeps **zero** top-level imports of `calendar_extended_views`!).
     - Specifically: name nested message classes on the widgets (`CalendarMonthView.DayFocused`, `CalendarMonthView.DayDrillRequested`, `CalendarFreeBusyView.DayFocused`) and define `on_calendar_month_view_day_focused`, `on_calendar_month_view_day_drill_requested`, `on_calendar_free_busy_view_day_focused` methods on `CalendarScreen`! Textual routes nested message classes to those method names automatically with **zero** `@on(...)` import needed!
2. **`calendar_screen_view.py`**:
   - Define `_ITEM_VIEW_MODES: frozenset[str] = frozenset({"agenda", "week", "month", "day", "free_busy"})`.
   - Include `"drill_into_day"` in `_INPUT_BLOCKED_ACTIONS`.
   - Split `#calendar-header` into `Vertical(id="calendar-header", classes="ds-toolbar h-auto")` with `#calendar-header-top` (`Calendar`, badge, range label, `Source`, `+ Item`, `Refresh`) and `#calendar-header-views` (`Agenda`, `Week`, `Month`, `Day`, `Free`, `Sync`, `<`, `Today`, `>`).
   - Mount `CalendarMonthView`, `CalendarDayView`, `CalendarFreeBusyView` (lazily imported inside `compose_content`) inside `#calendar-main-pane` with `classes="calendar-pane-hidden"`.
   - Update `sync_header`, `sync_pane_visibility`, `sync_views_and_inspector`, `select_item`, `check_action` (gating `drill_into_day` against `Input`/`Button`/`Select`/`Checkbox` and `_view_mode != "month"`), `set_view`, `move_item_selection`, `move_day_column`, `step_window` (using `shift_month` for Month, ±1d for Day, ±7d for Agenda/Week/Free-busy), `jump_today`, `focus_filter`, `drill_into_day`, and `handle_header_button_pressed`.
3. **`calendar_screen_ops.py`**:
   - Update `load_snapshot_for_screen` to fetch bounded `get_agenda` windows for `"month"` (`month_grid_bounds(_anchor_date)`), `"day"` (`[_anchor_date, _anchor_date + 1d)`), and `"free_busy"` (`[_week_start, _week_start + 7d)`).
   - Update `action_new_item` / `open_new_item_flow` to use `_ITEM_VIEW_MODES` and seed `default_date` from the focused day in Week, Month, Day, and Free-busy.
   - Update `action_edit_item` and `action_delete_item`:
     - For non-recurring items: keep existing direct modal / confirmation behavior unchanged.
     - For recurring occurrences (`is_occurrence_edit_locked(item)`):
       - Check `supports_exceptions = bool(scope is not None and hasattr(scope, "supports_occurrence_exceptions") and scope.supports_occurrence_exceptions(mode=mode))`.
       - If `supports_exceptions`: push `CalendarOccurrenceScopeModal(mode="edit"|"delete", ...)`.
         - On edit `"single"` → push `CalendarItemModal(..., edit_scope="single")` → call `scope.edit_occurrence_single(item_id, occ_start, patch, mode=mode)` and set `screen._reselect_calendar_item_id = created.id`.
         - On edit `"following"` → push `CalendarItemModal(..., edit_scope="following")` → call `scope.edit_occurrence_following(item_id, occ_start, patch, mode=mode)` and set `screen._reselect_calendar_item_id = created.id`.
         - On edit `"series"` → push `CalendarItemModal(..., edit_scope="series")` → call `scope.update_item(...)`.
         - On delete `"single"` → call `scope.cancel_occurrence(item_id, occ_start, mode=mode)`.
         - On delete `"series"` → call `scope.delete_item(item_id, mode=mode)`.
       - If NOT `supports_exceptions` (server mode):
         - On edit: push `CalendarItemModal(..., edit_scope="series", capability_notice=cap["user_message"])` → `update_item`.
         - On delete: push `ConfirmationDialog` explaining `"Delete entire recurring series '<title>'? Connected server does not support cancelling a single occurrence."` → `delete_item`.
4. **`calendar_screen_runtime.py`**:
   - Update `restore_state` to accept all 6 view modes `{"agenda", "week", "month", "day", "free_busy", "sync"}`.

- [ ] **Step 5: Update `tldw_chatbook/css/features/_calendar.tcss` and rebuild compiled CSS**

- Style `#calendar-header`, `#calendar-header-top`, `#calendar-header-views`, `.calendar-month-*`, `.calendar-day-*`, `.calendar-freebusy-*`, and `#calendar-scope-modal` strictly with `$ds-*` tokens from `tldw_chatbook/css/core/_variables.tcss` (zero hex literals; every selector uses the `calendar-` prefix so `build_css.py` splits everything into `screen_feature_calendar.tcss`).
- Rebuild CSS:
  ```bash
  .venv/bin/python tldw_chatbook/css/build_css.py
  ```

- [ ] **Step 6: Run targeted tests, guardrails, lint & typecheck, then finalize ADR-431 & `TASK-47974` (Green)**

Run targeted pytest suites:
```bash
.venv/bin/pytest \
  Tests/Calendar/test_calendar_occurrence_exceptions.py \
  Tests/Calendar/test_calendar_recurrence_and_views.py \
  Tests/Calendar/test_calendar_scope_service.py \
  Tests/Calendar/test_calendar_local_service.py \
  Tests/Calendar/test_calendar_db.py \
  Tests/Calendar/test_calendar_screen_local_caldav.py \
  Tests/UI/test_calendar_extended_views_models.py \
  Tests/UI/test_calendar_extended_views_ui.py \
  Tests/UI/test_calendar_modals_and_sync.py \
  Tests/UI/test_calendar_screen.py \
  Tests/UI/test_design_token_governance.py \
  Tests/UI/test_startup_import_budget.py -q
```

Run repo CI preflight gates:
```bash
.venv/bin/python scripts/check_adr_numbers.py
.venv/bin/python scripts/check_timestamp_writers.py
.venv/bin/python scripts/check_persistent_diagnostic_inventory.py
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python scripts/ruff_gate.py
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python scripts/mypy_gate.py
```

Update:
- `backlog/decisions/431-calendar-extended-views-and-occurrence-exceptions.md`: mark `Status: Accepted 2026-12-22 (implemented)`.
- `backlog/tasks/task-47974 - Calendar Month Day Free-busy views and occurrence exception editor.md`: check off ACs `#1`–`#4`, set `status: Done`, add ADR-431 + spec + plan references and concise implementation notes.

Commit Task 3 with explicit `git add`.
