# ADR-431: Calendar Extended Views (Month, Day, Free-Busy) and Occurrence Exceptions

Status: Accepted 2026-12-22 (implemented)
Date: 2026-12-22
Renumbered: From ADR-418 to ADR-431 on 2026-12-23, when PR #4337 and PR #4207 were merged together. ADR-418 stays with the older Kanban decision (dated 2026-12-08), per the 2026-10-25 owner rule.
Task: `TASK-47974`
Spec: [Calendar Extended Views and Occurrence Exceptions Design](../../Docs/superpowers/specs/2026-12-22-calendar-extended-views-design.md)
Plan: [Calendar Extended Views and Occurrence Exceptions Plan](../../Docs/superpowers/plans/2026-12-22-calendar-extended-views.md)
Amends: [ADR-386](386-calendar-local-server-interop-and-screen.md)
Preserves: [ADR-097](097-startup-import-and-lazy-screen-budget.md), [ADR-126](126-complete-local-backup-and-recovery.md), [ADR-150](150-design-token-system-and-design-language.md), [ADR-161](161-component-pattern-library.md), [ADR-299](299-tui-keybinding-and-footer-hint-conventions.md), [ADR-353](353-sqlite-store-kernel.md)

## Context

ADR-386 shipped Chatbook's Calendar v1 workbench (`CalendarScreen`) with Agenda (`1`), Week (`2`), and CalDAV Sync (`3`) views and intentionally locked recurring occurrence edits to series-level non-temporal metadata fields (`title`, `description`, `location`, `timezone`, `status`, `local_tags`). Users need broader temporal planning views (Month grid, Day schedule with free gaps, and 7-day Free-busy availability overview) plus per-occurrence recurrence editing and cancellation (`This occurrence only`, `This and following`, `Entire series`) in `local` mode, while remaining honest and resilient when connected to `tldw_server` (whose `tldw_server#3019` contract exposes no `GET /items/{id}`, omits `rrule`/`exdate` from `/views/agenda`, and has no server free-busy or occurrence-override endpoints).

## Decision

1. **Client-side Month, Day, and Free-busy views computed over `get_agenda` with `local` and `server` parity.**
   - Compute Month (`4`), Day (`5`), and Free-busy (`6`) view models purely in `UI/Calendar/calendar_models.py` (zero Textual imports) from bounded `scope.get_agenda(...)` windows, expanding multi-day all-day items (`[start_date, end_date)` half-open per RFC 5545 / `recurrence.py::all_day_overlaps_window`) and cross-midnight timed items across every civil day they cover:
     - **Month (`4`)**: Monday–Sunday calendar grid covering the full month of `_anchor_date` (28–42 days, well within `MAX_QUERY_WINDOW_DAYS = 90`). `h`/`l` moves focused day ±1 day; `j`/`k` cycles items within the focused day; `[`/`]` shifts ±1 month; `Enter` drills into Day (`5`) on the focused date.
     - **Day (`5`)**: Single civil day (`_anchor_date`) with an All-day strip plus chronological timed schedule and explicit `Free` gap rows between non-cancelled timed events. `[`/`]` shifts ±1 day; `j`/`k` cycles selectable items.
     - **Free-busy (`6`)**: 7-day availability overview (`_week_start()`..`+6d`, Mon–Sun) merging overlapping non-cancelled busy intervals (excluding `status in {"cancelled", "canceled"}` and untimed `todo` items) and computing explicit free windows across default `08:00–20:00` working hours, while surfacing out-of-hours busy items explicitly. `[`/`]` shifts ±7 days; `h`/`l` moves focused day; `j`/`k` cycles busy items.
   - Keep `3` pinned to `Sync` (preserving existing keybindings and test contracts); add `4` Month, `5` Day, `6` Free-busy and update footer hint spec to `("1-6", "view", "set_view")`.
   - Gate `Binding("enter", "drill_into_day", "Open day", show=False)` strictly to `screen._view_mode == "month"` (and not when focus is on `Input`, `Button`, `Select`, or `Checkbox`) in `check_action` and include `"drill_into_day"` in `_INPUT_BLOCKED_ACTIONS` so `Enter` on buttons, inputs, selects, checkboxes, or modals is never hijacked.

2. **Zero SQLite schema bump (`SCHEMA_VERSION` stays `2`) via `EXDATE` + detached exception items and atomic `create_item_in_tx`.**
   - Represent local recurrence exceptions without adding tables or columns to `LocalCalendarDB` (preserving `SCHEMA_VERSION == 2` and avoiding `Calendar_Interop/recovery.py` / `Backup_Recovery` churn):
     - **Cancel single occurrence (`cancel_occurrence`)**: Atomically append the normalized occurrence start (`YYYY-MM-DD` for `all_day`, UTC ISO instant for timed) to the master item's `calendar_recurrences.exdate` (deduplicated; if the occurrence came from `rdate`, remove it from `rdate` as well so it cannot reappear) and bump the master's `updated_at` via `LocalCalendarDB.touch_item_updated_at_in_tx`.
     - **Edit single occurrence (`edit_occurrence_single`)**: Inside one `with self.db.transaction() as conn:` transaction, add the original occurrence start to the master's `exdate` (and remove from `rdate` if present), bump `master.updated_at` via `touch_item_updated_at_in_tx`, anchor omitted temporal fields on `occurrence_start` (preserving master duration on `start_at`-only moves and `start_at=None` for recurring `due_at`-only todos), and insert a new non-recurring `tldw` item via `LocalCalendarDB.create_item_in_tx` linked via `copied_from_item_id = master.id` and provenance metadata (`recurrence_exception_of`, `recurrence_original_start`), carrying merged local tags.
     - **Edit this and following (`edit_occurrence_following`)**: Compute `(parent_rule, child_rule)` via `split_rrule_at(...)` in `Calendar_Interop/recurrence.py`:
       - Reject rules with `complex_clauses` and `RDATE`-only recurrences (`rec.rrule is None`) fail-closed with `CalendarValidationError`.
       - When `split_start <= anchor_start`, treat as a whole-series edit in place rather than emitting an invalid `UNTIL < d0`.
       - Otherwise, inside one DB transaction, truncate the master's `RRULE` to `UNTIL` immediately before `split_start` (stripping `COUNT`), partition `rdate`/`exdate` around `split_start`, bump `master.updated_at` via `touch_item_updated_at_in_tx`, adjust `child_rule.byday` if a `WEEKLY;BYDAY=...` occurrence was moved to a new weekday without a custom `RRULE` (so the edited occurrence never vanishes), and insert a new recurring `tldw` series starting at the edited occurrence with `child_rule` (computing `consumed_before_split` directly from rule expansion strictly before `split_start` so `COUNT` remains exact even in the presence of `RDATE`s and `EXDATE`s) linked via `copied_from_item_id = master.id` and `recurrence_split_from` metadata.

3. **Explicit capability gating for `server` mode without breaking `get_capabilities`.**
   - Keep `CalendarScopeService.get_capabilities(mode="server")` unchanged (returning `[]` when healthy) so existing server capability tests and recovery banners remain backwards-compatible.
   - Expose `CalendarScopeService.supports_occurrence_exceptions(mode=None) -> bool` (`True` when resolved mode is `local` with an active `local_service`, `False` in `server` mode) and `occurrence_exception_capability(mode=None) -> dict[str, Any]` describing the honest limitation (`reason_code="capability_missing"`).
   - Expose explicit `cancel_occurrence`, `edit_occurrence_single`, and `edit_occurrence_following` methods on `CalendarScopeService` (enforcing `calendar.items.update.{local|server}` policy and failing cleanly with `CalendarError` if called in `server` mode).
   - In `CalendarScreen`, clicking `e` or `d` on a recurring occurrence in `local` mode opens `CalendarOccurrenceScopeModal` to pick scope; in `server` mode, `e` degrades honestly to the existing series-locked `CalendarItemModal` with a clear capability notice banner, and `d` clarifies that deleting removes the entire server series.

4. **Lazy UI module boundary and `80x24` two-row header layout (ADR-097, ADR-150, ADR-161).**
   - Place `CalendarMonthView`, `CalendarDayView`, and `CalendarFreeBusyView` in a dedicated lazily-imported `UI/Calendar/calendar_extended_views.py` so `calendar_screen.py` adds zero top-level imports and zero repeating timers.
   - Split `#calendar-header` into two 1-line compact rows (`#calendar-header-top` holding title, source badge, range label, `Source`, `+ Item`, and `Refresh`; `#calendar-header-views` holding `Agenda`, `Week`, `Month`, `Day`, `Free`, `Sync`, `<`, `Today`, and `>`) styled exclusively with `$ds-*` tokens in `tldw_chatbook/css/features/_calendar.tcss` (rebuilt via `python tldw_chatbook/css/build_css.py`) so every button fits within `80x24` (`≤ 67` cols inside the `76`-col inset width) without clipping.

## Alternatives Considered

- **Bumping `LocalCalendarDB` to `SCHEMA_VERSION = 3` with a `calendar_occurrence_overrides` table:** Rejected because `EXDATE` + detached exception items (`copied_from_item_id` + `metadata_json`) already satisfies RFC 5545 semantics, renders seamlessly in Agenda/Week/Month/Day/Free-busy with zero changes to `CalendarViewService` expansion, and avoids schema migration + ADR-126 `Backup_Recovery` / `recovery.py` churn.
- **Reordering view keys to `1` Agenda, `2` Week, `3` Month, `4` Day, `5` Free-busy, `6` Sync:** Rejected because `3` → `Sync` is already established across `CalendarScreen` and pinned by 8 existing tests. Keeping `3` as Sync and adding `4`/`5`/`6` is strictly additive and preserves muscle memory.
- **Synthesizing server-mode occurrence exceptions via client-side `PATCH /items/{id}`:** Rejected because `tldw_server#3019` has no `GET /items/{id}` and omits `rrule`/`exdate` from `/views/agenda`; patching `recurrence` without reading the authoritative `RRULE` would silently overwrite or corrupt the server series.
- **Estimating split `COUNT` as `rule.count - occurrence_index`:** Rejected because `RDATE` occurrences carry synthetic indices `>= highest_rule_index + 1` in `recurrence.py`, which would miscalculate or underflow remaining occurrences; counting rule-generated occurrences strictly before `split_start` is exact across `EXDATE`s, `RDATE`s, and DST transitions.

## Consequences

- **Positive:** Users gain full keyboard-navigable Month, Day, and Free-busy views across both `local` and `server` modes plus atomic `This occurrence only` / `This and following` / `Entire series` editing and single-occurrence cancellation in `local` mode, with zero DB schema migration, zero startup import regression, and zero repeating timers.
- **Trade-offs:** Detached single-occurrence exception items are independent `calendar_items` rows linked via `copied_from_item_id` / `metadata`; deleting the parent series later does not automatically cascade-delete previously detached exceptions (matching standard iCalendar detached-event behavior, and clearly documented). Server-mode occurrence exceptions remain capability-gated until `tldw_server` adds occurrence-override or `GET /items/{id}` endpoints.
