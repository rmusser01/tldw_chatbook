# Calendar Home Dashboard Upcoming Widget — Design Spec

- **Task:** `TASK-47972` (Calendar: Home dashboard upcoming widget)
- **Date:** 2026-12-21
- **Status:** Approved
- **Governing ADR:** `backlog/decisions/386-calendar-local-server-interop-and-screen.md`

```text
ADR required: no
ADR path: backlog/decisions/386-calendar-local-server-interop-and-screen.md
Reason: Directly implements ADR-386's explicit Home dashboard handoff and extends the existing BaseAppScreen.apply_navigation_context pattern (matching SchedulesWorkbench) without changing storage schemas, provider boundaries, or security policy.
```

---

## 1. Goal & Scope

Surface an **Upcoming Calendar** summary widget on the Home dashboard (`UI/Screens/home_screen.py`) giving immediate visibility into near-term events, dated todos, and Scheduled Tasks projections for the active Calendar source mode (`local` or `server`) with one-click/one-key navigation into the F11 Calendar destination (`TAB_CALENDAR`), while strictly preserving:

- **Zero cold-boot DB creation:** Mounting/loading Home on a fresh profile never creates `tldw_chatbook_calendar.db` on disk (`Tests/App/test_boot_no_feature_db_files.py`).
- **Zero pre-import payload growth:** Adding zero new top-level imports to `home_screen.py` or `calendar_screen.py` so `Tests/Performance/test_screen_preimport_payload_budget.py` remains green.
- **Zero repeating timers:** Refresh is driven solely by `HomeScreen.on_screen_resume()`, runtime source changes, or explicit refresh — completely decoupled from `_home_auto_refresh_tick` / `_sync_home_triage()`.
- **Full design-token and markup safety:** `$ds-*` tokens exclusively (`ADR-150`, `ADR-161`) and literal, injection-proof rendering of user titles (`rich.text.Text` on `Button`, `markup=False` on `Static`).

### Out of Scope
- Editing, completing, or creating Calendar items directly from Home (clicking opens F11 Calendar).
- Outbound sync, CalDAV sync triggers from Home, or custom configurable window/filter selectors on Home.
- Modifying pinned Home rail section IDs (`HOME_RAIL_SECTION_IDS`) or `summarize_home_dashboard().sections`.

---

## 2. Architecture & Component Boundaries

### 2.1 Pure Loader & State (`tldw_chatbook/Home/calendar_upcoming.py`)

New Textual-free module containing immutable view models and the async data loader:

- **`HomeCalendarUpcomingRow` (frozen dataclass):**
  - `row_id: str` — deterministic widget key (`f"cal-row-{index}"`).
  - `item_id: str` — `CalendarViewItemResponse.id` (including occurrence IDs like `"12:occ:0"` or projection IDs like `"projection:scheduled_task:42"`).
  - `calendar_item_id: int | None` — `CalendarViewItemResponse.calendar_item_id` (`None` for Scheduled Task projections).
  - `title: str` — single-line sanitized display title (newlines/control chars collapsed to single spaces, truncated safely for display while preserving full navigation IDs).
  - `when_label: str` — compact local-timezone time string (`"Today 14:00"`, `"Today (All day)"`, `"Tomorrow 09:30"`, or `"Wed Dec 23 11:00"`).
  - `badge_label: str` — concise kind/ownership cue (`"Event"`, `"Todo"`, `"Schedule"`, `"External"`).
  - `anchor_date_iso: str` — local `YYYY-MM-DD` date passed to `CalendarScreen.apply_navigation_context` so the target item lands inside Calendar's loaded 14-day Agenda window.
  - `source_owner: str` — `"tldw"`, `"provider"`, or `"linked_projection"`.

- **`HomeCalendarUpcomingState` (frozen dataclass):**
  - `status: Literal["loading", "ready", "empty", "unavailable"]`
  - `source_mode: Literal["local", "server"]`
  - `rows: tuple[HomeCalendarUpcomingRow, ...]` (at most `limit = 5`)
  - `total_count: int` (total matching upcoming items in the 7-day window before truncation)
  - `message: str` (non-empty concise status copy for `"loading"`, `"empty"`, or `"unavailable"`; never raw exception text)

- **`async def load_home_calendar_upcoming(app: Any, *, now: datetime | None = None, limit: int = 5, days: int = 7) -> HomeCalendarUpcomingState`:**
  1. **Zero `getattr`/`hasattr` on app-like receivers (`test_app_string_lookup_census.py`):** All attribute access on `app` uses direct attribute access inside `try ... except AttributeError:` (never `getattr(app, ...)` / `hasattr(app, ...)`).
  2. **Minimal stub tolerance:** If `app` is `None` or exposes none of `get_calendar_active_source`, `calendar_scope_service`, or `scheduling_service`, return `status="empty", source_mode="local"` cleanly (preserving full compatibility with `HomeHarness` test doubles).
  3. **Source resolution:** Read active source via `app.get_calendar_active_source()` (falling back to `"local"` if absent).
  4. **Fresh-profile local fast path (zero DB creation, zero `Calendar_Interop` import):**
     - When `source_mode == "local"`, `app.get_existing_calendar_scope_service() is None`, and `not app.has_local_calendar_db()`:
       - Inspect `app.scheduling_service` (via `try ... except AttributeError`) via a lightweight read-only check `_has_any_local_scheduled_items(scheduling_service)` covering local tasks, local watchlist/briefing/dreams projections, and local automation definitions.
       - If no local scheduled items exist, return `HomeCalendarUpcomingState(status="empty", source_mode="local", rows=(), total_count=0, message="No upcoming calendar items in the next 7 days.")` immediately — **never creating `tldw_chatbook_calendar.db`, leaving `app._calendar_scope_service` as `None`, and importing zero `Calendar_Interop` modules**.
       - If local scheduled items *do* exist, obtain `scope = app.calendar_scope_service` and call `await scope.peek_agenda(...)` so projections use `LocalCalendarService._load_local_scheduled_projections()` directly without creating `tldw_chatbook_calendar.db`.
  5. **Populated local / injected / server path & western-timezone all-day window:**
     - Compute local wall-clock `now_local` (`now.astimezone()` if provided else `datetime.now().astimezone()`) and `now_utc = now_local.astimezone(timezone.utc)`.
     - Query `[min(now_utc, local_day_start_utc), now_utc + timedelta(days=days))` (where `local_day_start_utc` is `00:00:00` of `now_local.date()` in UTC — ensuring today's all-day events are never dropped after UTC midnight in negative-offset timezones like `America/Los_Angeles`).
     - Post-filter chronologically sorted `response.items`:
       - Keep **all-day** items whose local end/anchor date is `>= now_local.date()` and start/anchor date `< (now_local + timedelta(days=days)).date()`.
       - Keep **timed** items whose `end_at` (or `start_at`/`due_at` when instantaneous) is `>= now_utc` (retaining in-progress events while dropping already-finished meetings earlier today).
     - Slice to `limit = 5`, preserving `total_count = len(filtered_items)`.
     - Return `status="ready"` when rows exist, or `status="empty"` when zero items match.
  6. **Redacted error mapping (`server` & policy resilience):**
     - Never interpolate raw exception messages (which may contain URLs, tokens, or file paths) into UI copy.
     - Map exceptions by type to fixed user-facing strings:
       - `CalendarRouteDisabledError` → `"Calendar is not enabled on the server."`
       - `AuthenticationError` / `CalendarPermissionDenied` → `"Sign in or check Calendar server permissions."`
       - `PolicyDeniedError` → `"Calendar access is blocked by runtime policy."`
       - Any other server/connection/unexpected exception → `"Calendar unavailable on server."` (in `server` mode) or `"Local calendar unavailable."` (in `local` mode).

### 2.2 Non-DB-Creating Peek Contract (`Calendar_Interop/` & `app_calendar_wiring.py`)

- **`tldw_chatbook/app_calendar_wiring.py` (`CalendarServiceWiringMixin`):**
  - `get_calendar_active_source(self) -> str`: single-sourced helper resolving active runtime source (`"local"` or `"server"`), reused by `_build_calendar_services()`.
  - `has_local_calendar_db(self) -> bool`: returns `True` if `self._local_calendar_service` already holds an open/in-memory DB (`_db is not None` or `is_memory_db`), or if `(_source_wiring.get_user_data_dir() / "tldw_chatbook_calendar.db").exists()`. Never creates a file or builds services.
  - `get_existing_calendar_scope_service(self) -> Any | None`: returns `self._calendar_scope_service` without triggering `_build_calendar_services()`.
  - *Why public methods on `CalendarServiceWiringMixin`?* Keeps `app.py` and `app_service_wiring.py` completely untouched (0 spare ratchet lines) and obeys `Tests/Architecture/test_app_string_lookup_census.py` (no new `getattr(app, ...)` or private-attribute lookups in `Home/` or `UI/Screens/`).

- **`tldw_chatbook/Calendar_Interop/local_calendar_service.py`:**
  - Add `async def peek_agenda(self, start_at, end_at, calendar_ids=None, include_scheduled_tasks=True, *, include_provider_tombstones=False) -> CalendarViewResponse`:
    - Always runs `self._enforce("calendar.views.list.local")`.
    - Checks whether local calendar DB exists/is open (`self._db is not None or self.is_memory_db or self.db_path.exists()`).
    - **If absent on disk:** Does **not** access `self.db` (never creates `tldw_chatbook_calendar.db`). Validates window via `validate_query_window(start_at, end_at)`, loads only `_load_local_scheduled_projections(window_start, window_end)` when `include_scheduled_tasks` is True, sorts with `_sort_key_for_view_item`, and returns `CalendarViewResponse`.
    - **If open or present on disk:** Runs the synchronous SQLite item expansion off the UI event loop via `await asyncio.to_thread(...)` when `not self.is_memory_db` (and inline when `self.is_memory_db` so `:memory:` SQLite stays on its owning thread), then merges async `_load_local_scheduled_projections(...)` on the event loop, returning the exact same `CalendarViewResponse` as `get_agenda()`.

- **`tldw_chatbook/Calendar_Interop/calendar_scope_service.py`:**
  - Add `async def peek_agenda(self, start_at, end_at, calendar_ids=None, include_scheduled_tasks=True, mode=None) -> CalendarViewResponse`:
    - In `"local"` mode: delegates to `local_service.peek_agenda(...)` (or falls back to `get_agenda(...)` for test stubs that only implement `get_agenda`).
    - In `"server"` mode: delegates to `server_service.get_agenda(...)`.

### 2.3 Home Upcoming Widget (`tldw_chatbook/Widgets/Home/home_calendar_upcoming.py`)

- `HomeCalendarUpcomingWidget(RecomposeCaptureGuard, Vertical)`:
  - Imports **only** stdlib, `rich.text.Text`, Textual widgets/containers, and `HomeCalendarUpcomingState` / `HomeCalendarUpcomingRow` (zero `Calendar_Interop` imports).
  - Imported **function-locally** inside `HomeScreen.compose_content()` so `home_screen.py` gains **0** top-level imports (`preimport-payload` stays untouched).
  - Layout:
    - Compact header bar (`Horizontal.home-calendar-header`):
      - `#home-calendar-heading` (`Static`, `markup=False`): e.g. `"Upcoming Calendar · Local (3)"` or `"Upcoming Calendar · Server (5 of 12)"` or `"Upcoming Calendar · Local"`.
      - `#home-calendar-open-btn` (`Button`, `id="home-calendar-open-btn"`, label `"Open Calendar"`): always present so the user has one-click access to F11 Calendar in populated, empty, and unavailable states.
    - Body (`Vertical#home-calendar-body`):
      - When `status == "ready"` and `rows` is non-empty: up to 5 compact single-line focusable `Button` rows (`id=f"home-calendar-row-{idx}"`, class `home-calendar-row`), storing `row_payload: HomeCalendarUpcomingRow` on the button instance, with label wrapped in `rich.text.Text(f"{row.when_label}  [{row.badge_label}]  {row.title}")` so arbitrary brackets in user titles are never parsed as Rich markup.
      - Otherwise (`loading` / `empty` / `unavailable`): a single `#home-calendar-status` `Static(..., markup=False, classes="home-calendar-empty")`.
  - **`sync_state(state: HomeCalendarUpcomingState)`:**
    - Equality-gated (`if state == self._state: return`) to avoid redundant DOM churn.
    - Updates `#home-calendar-heading` in place (`update(heading, layout=False)`) and reconciles `#home-calendar-body` cleanly without recomposing `HomeScreen` or touching `#home-triage-grid`.

### 2.4 Home Screen Integration (`tldw_chatbook/UI/Screens/home_screen.py`)

- **`compose_content()`:** Yields `HomeCalendarUpcomingWidget(id="home-calendar-upcoming", classes="ds-panel")` directly below `#home-triage-grid`.
- **Per-visit refresh (`_CompletionReceiver`-safe):** `on_screen_resume()` calls `self._refresh_home_calendar_upcoming()`, a plain method that checks `run_worker = getattr(self, "run_worker", None); if not callable(run_worker): return` before dispatching `run_worker(self._run_home_calendar_upcoming_refresh, exclusive=True, group="home-calendar-upcoming")`. This preserves `Tests/Performance/test_home_hidden_completion.py`'s `_CompletionReceiver` contract (which invokes `HomeScreen.on_screen_resume(receiver)` on a non-Textual stub without `run_worker`).
- **Source-flip refresh:** Adds `on_runtime_source_changed()` and `async def handle_runtime_backend_changed(runtime_backend)` on `HomeScreen` to re-run `self._refresh_home_calendar_upcoming()` when the global runtime source switches while Home is mounted.
- **No timer coupling:** `_home_auto_refresh_tick()` and `_sync_home_triage()` **never** touch `#home-calendar-upcoming` or schedule `_refresh_home_calendar_upcoming()`.
- **Stale-completion guard:** Increments `self._home_calendar_refresh_gen: int` on every dispatch; before applying a result, verifies `gen == self._home_calendar_refresh_gen and self.is_mounted and self.is_attached and self.app.screen is self`.
- **Button dispatch (`handle_home_button`):**
  - `button_id == HOME_CALENDAR_OPEN_BUTTON_ID`: `event.stop()`, emits `NavigateToScreen(TAB_CALENDAR, screen_context={CALENDAR_NAV_CONTEXT_SOURCE_MODE: state.source_mode})`.
  - `button_id.startswith(HOME_CALENDAR_ROW_PREFIX)`: `event.stop()`, reads `event.button.row_payload` and emits `NavigateToScreen(TAB_CALENDAR, screen_context={...})` with `item_id`, `calendar_item_id`, `anchor_date`, `view_mode="agenda"`, and `source_mode`.

### 2.5 Styling & 24-Row Terminal Budget (`tldw_chatbook/css/core/_variables.tcss` & `css/features/_home.tcss`)

- Add two Home calendar sizing tokens to `tldw_chatbook/css/core/_variables.tcss` beside `$ds-home-followup-row-height`:
  - `$ds-home-calendar-max-height: 8;`
  - `$ds-home-calendar-body-max-height: 5;`
- Strict `$ds-*` tokens only in `tldw_chatbook/css/features/_home.tcss` (rebuilt via `python tldw_chatbook/css/build_css.py`):
  - `#home-calendar-upcoming`: `height: auto; max-height: $ds-home-calendar-max-height; margin: $ds-space-1 $ds-space-0 $ds-space-0 $ds-space-0; padding: $ds-space-0 $ds-space-1; border: solid $ds-column-line; background: $ds-surface-panel;`
  - `.home-calendar-header`: `height: $ds-home-compact-row-height; min-height: $ds-home-compact-row-height; width: $ds-width-full;`
  - `#home-calendar-heading`: `width: $ds-width-fill; color: $ds-text-primary; text-style: bold;`
  - `#home-calendar-open-btn`: `height: $ds-home-compact-row-height; min-height: $ds-home-compact-row-height; padding: $ds-space-0 $ds-space-1; border: none; background: $ds-surface-raised; color: $ds-text-primary;` (with `:focus` using `$ds-focus-bg` / `$ds-focus-fg`)
  - `#home-calendar-body`: `height: auto; max-height: $ds-home-calendar-body-max-height; overflow-y: auto; overflow-x: hidden;`
  - `.home-calendar-row`: `width: $ds-width-full; min-width: $ds-size-0; height: $ds-home-compact-row-height; min-height: $ds-home-compact-row-height; padding: $ds-space-0 $ds-space-1; border: none; text-align: left; content-align: left middle; text-wrap: nowrap; text-overflow: ellipsis; background: $ds-surface-panel; color: $ds-text-primary;` (with `:focus` using `$ds-focus-bg` / `$ds-focus-fg`)
  - `.home-calendar-empty`: `height: $ds-home-compact-row-height; color: $ds-text-muted; padding: $ds-space-0 $ds-space-1;`
- **24-row budget:** Empty/unavailable panel = 4 rows (border top + header + 1 empty line + border bottom); populated 5-item panel = max 8 rows (border top + header + 5 single-line rows + border bottom). Leaves 13–17 rows for `#home-triage-grid` (`min_height: 12`) at `120x24`.

### 2.6 Cross-Screen Navigation Contract (`Constants.py`, `CalendarScreen`)

- Add constants to `tldw_chatbook/Constants.py`:
  - `CALENDAR_NAV_CONTEXT_ITEM_ID = "item_id"`
  - `CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID = "calendar_item_id"`
  - `CALENDAR_NAV_CONTEXT_ANCHOR_DATE = "anchor_date"`
  - `CALENDAR_NAV_CONTEXT_VIEW_MODE = "view_mode"`
  - `CALENDAR_NAV_CONTEXT_SOURCE_MODE = "source_mode"`
- Add `CalendarScreen.apply_navigation_context(self, context: Mapping[str, Any]) -> None` delegating to `calendar_screen_runtime.apply_navigation_context(self, context)`:
  1. Validates/applies `view_mode` (`"agenda"` or `"week"`, default `"agenda"` when targeting an item).
  2. Parses ISO `YYYY-MM-DD` `anchor_date` into `screen._anchor_date` (ignores malformed values safely).
  3. Validates/applies `source_mode` (`"local"` or `"server"`) onto `screen._source_mode_override` when explicitly requested and different from active mode (or `None` when matching active mode).
  4. When `item_id` or `calendar_item_id` is supplied:
     - Clears conflicting filters (`search_query=""`, `kind=None`, `calendar_ids=frozenset()`, `include_scheduled_tasks=True`) so the target item (including Scheduled Task projections) is never hidden from `resolve_reselection()`.
     - Sets `screen._reselect_item_id` and `screen._reselect_calendar_item_id`.
  5. **Pre-mount lifecycle safety (`app_navigation.py:986-1050`):** Because `CalendarScreen` is non-reusable and `app_navigation.py` invokes `restore_state()` → `apply_navigation_context()` *before* `push_screen()` mounts the screen, steps 1–4 safely mutate in-memory screen state pre-mount (overriding any restored filters/date). Only when `screen.is_mounted` is `True` does `apply_navigation_context()` touch DOM filter widgets, sync the header, and call `screen.refresh_calendar()` (avoiding pre-mount `QueryError` and double-refresh on initial push).

---

## 3. Verification & Acceptance Criteria Traceability

| AC | Verification |
|---|---|
| **AC #1** (Upcoming summary for active mode + truthful empty state) | `Tests/Calendar/test_home_calendar_upcoming.py` (local events, dated todos, recurrences, scheduled-task projections, 5-item cap + `total_count`, server mode populated + unavailable states, empty state) |
| **AC #2** (Never creates `tldw_chatbook_calendar.db` on fresh profile; ADR-097 budgets) | `Tests/Calendar/test_home_calendar_upcoming.py` (asserts `not db_path.exists()` and `app._calendar_scope_service is None` on fresh profile, and `not db_path.exists()` even when scheduled projections exist), `Tests/App/test_boot_no_feature_db_files.py`, `Tests/Performance/test_screen_preimport_payload_budget.py`, `Tests/Architecture/test_app_string_lookup_census.py` |
| **AC #3** (Navigation to F11 Calendar focusing item, `markup=False` safety, `$ds-*` tokens) | `Tests/UI/test_home_calendar_upcoming_widget.py` (row click + `Open Calendar` emit `NavigateToScreen(TAB_CALENDAR, ...)`, `CalendarScreen.apply_navigation_context` focuses item & clears conflicting filters, `[red]Meeting[/red]` literal rendering), `Tests/UI/test_design_token_governance.py`, `Tests/UI/test_css_bundle_sync_guard.py` |
| **AC #4** (Automated UI & startup tests, zero repeating timers) | AST timer guard in `Tests/Calendar/test_home_calendar_upcoming.py`, `Tests/Architecture/test_timer_path_static_update_inventory.py`, `Tests/Home/`, `Tests/UI/test_home_screen.py`, `Tests/UI/test_home_triage_rail.py`, `Tests/Performance/test_home_hidden_completion.py` |
