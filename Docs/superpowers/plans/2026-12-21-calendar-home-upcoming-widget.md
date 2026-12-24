# Calendar Home Dashboard Upcoming Widget Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a compact, non-DB-creating Upcoming Calendar widget to the Home dashboard with one-click navigation into the F11 Calendar screen focusing the selected item.

**Architecture:** Three cleanly isolated layers: (1) a DB-creation-free `peek_agenda` contract on `LocalCalendarService`/`CalendarScopeService` + public helpers on `CalendarServiceWiringMixin` feeding a pure-data `Home/calendar_upcoming.py` loader, (2) a cross-screen `CALENDAR_NAV_CONTEXT_*` contract implemented by `CalendarScreen.apply_navigation_context`, and (3) a lazy-imported Textual-only `HomeCalendarUpcomingWidget` mounted below `#home-triage-grid` with strict `$ds-*` tokens and zero repeating timers.

**Tech Stack:** Python 3.12, Textual 8.x, SQLite (lazy `LocalCalendarDB`), Rich `Text`, Pydantic v2 (`CalendarViewResponse`), pytest / pytest-asyncio.

**Spec:** `Docs/superpowers/specs/2026-12-21-calendar-home-upcoming-widget-design.md`

```text
ADR required: no
ADR path: backlog/decisions/386-calendar-local-server-interop-and-screen.md
Reason: Directly implements ADR-386's explicit Home dashboard handoff and extends the existing BaseAppScreen.apply_navigation_context pattern (matching SchedulesWorkbench) without changing storage schemas, provider boundaries, or security policy.
```

## Global Constraints

- **Worktree:** All edits and tests execute in `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/calendar-home-widget` on branch `feat/calendar-home-widget`. Never touch the root checkout.
- **Zero cold-boot DB creation (AC #2):** Loading Home on a fresh profile must never create `tldw_chatbook_calendar.db` on disk, and must leave `app._calendar_scope_service` as `None` when no local calendar DB and no scheduled tasks exist.
- **Zero pre-import payload growth (AC #2):** Add zero new top-level imports to `tldw_chatbook/UI/Screens/home_screen.py` or `tldw_chatbook/UI/Calendar/calendar_screen.py`. Import `HomeCalendarUpcomingWidget` function-locally inside `HomeScreen.compose_content()` and `Home/calendar_upcoming.py` function-locally inside the async worker.
- **Zero `getattr`/`hasattr` on app-like receivers (`test_app_string_lookup_census.py`):** Never call `getattr(app, ...)` or `hasattr(app, ...)` on any receiver named `app`, `app_instance`, `tldw_app`, `_app`, or `_app_instance` inside `tldw_chatbook/`. Use direct attribute access inside `try ... except AttributeError:`.
- **Zero repeating timers (AC #4):** No `set_interval` in any new file; never invoke Calendar refresh from `HomeScreen._home_auto_refresh_tick()` or `HomeScreen._sync_home_triage()`.
- **`_CompletionReceiver` safety (`test_home_hidden_completion.py`):** `HomeScreen._refresh_home_calendar_upcoming()` must guard `run_worker` availability before calling `self.run_worker(...)`.
- **Design tokens & CSS bundle (`ADR-150`, `ADR-161`):** Every visual value in `css/features/_home.tcss` uses `$ds-*` tokens from `css/core/_variables.tcss`. Never edit `tldw_cli_modular.tcss` by hand; rebuild with `python tldw_chatbook/css/build_css.py`.
- **Markup safety & error redaction (AC #3):** Render user titles via `rich.text.Text(...)` on `Button` and `markup=False` on `Static`. Never interpolate raw exception messages into UI copy or persistent warning logs.
- **24-row terminal budget:** `#home-calendar-upcoming` uses 1-line rows with `max-height: $ds-home-calendar-max-height` (`8`) and body `max-height: $ds-home-calendar-body-max-height` (`5`) so `120x24` terminals never clip `#home-triage-grid`.

---

## File Structure

- Modify: `tldw_chatbook/app_calendar_wiring.py` — add `get_calendar_active_source()`, `has_local_calendar_db()`, `get_existing_calendar_scope_service()` on `CalendarServiceWiringMixin`.
- Modify: `tldw_chatbook/Calendar_Interop/local_calendar_service.py` — add `peek_agenda(...)` (never creates `tldw_chatbook_calendar.db` when absent; offloads file-backed SQLite expansion via `asyncio.to_thread`, inline for `:memory:`).
- Modify: `tldw_chatbook/Calendar_Interop/calendar_scope_service.py` — add `peek_agenda(...)` routing to `local_service.peek_agenda` / `server_service.get_agenda`.
- Create: `tldw_chatbook/Home/calendar_upcoming.py` — immutable state/row dataclasses, time/badge formatting, western-timezone all-day window filter, redacted error mapping, and `load_home_calendar_upcoming(app, ...)`.
- Create: `Tests/Calendar/test_home_calendar_upcoming.py` — unit/integration/AST-timer tests for Task 1.
- Modify: `tldw_chatbook/Constants.py` — add `CALENDAR_NAV_CONTEXT_*` keys.
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen.py` — add `apply_navigation_context(context)` delegating to `calendar_screen_runtime.py`.
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_runtime.py` — implement pre-mount-safe `apply_navigation_context(screen, context)` with filter clearing and mounted refresh.
- Modify: `Tests/Calendar/test_calendar_app_wiring.py` — tests for `CalendarScreen.apply_navigation_context`.
- Modify: `tldw_chatbook/css/core/_variables.tcss` — add `$ds-home-calendar-max-height: 8;` and `$ds-home-calendar-body-max-height: 5;`.
- Modify: `tldw_chatbook/css/features/_home.tcss` & rebuild `tldw_chatbook/css/tldw_cli_modular.tcss`.
- Create: `tldw_chatbook/Widgets/Home/home_calendar_upcoming.py` — `HomeCalendarUpcomingWidget`, `HOME_CALENDAR_OPEN_BUTTON_ID`, `HOME_CALENDAR_ROW_PREFIX`.
- Modify: `tldw_chatbook/UI/Screens/home_screen.py` — mount widget below `#home-triage-grid`, fire worker on `on_screen_resume` & runtime source changes, dispatch button presses to `TAB_CALENDAR`.
- Create: `Tests/UI/test_home_calendar_upcoming_widget.py` — UI, navigation, `120x24` layout, markup-safety, hidden-completion, and AST timer tests.

---

### Task 1: Non-DB-Creating Calendar Peek Contract & Pure `Home/calendar_upcoming.py` Loader

**Files:**
- Modify: `tldw_chatbook/app_calendar_wiring.py:70-121`
- Modify: `tldw_chatbook/Calendar_Interop/local_calendar_service.py:730-760`
- Modify: `tldw_chatbook/Calendar_Interop/calendar_scope_service.py:210-250`
- Create: `tldw_chatbook/Home/calendar_upcoming.py`
- Create: `Tests/Calendar/test_home_calendar_upcoming.py`

**Interfaces:**
- Consumes: `LocalCalendarService._load_local_scheduled_projections`, `CalendarViewService.agenda`, `validate_query_window`, `_sort_key_for_view_item`, `CalendarServiceWiringMixin`.
- Produces:
  - `CalendarServiceWiringMixin.get_calendar_active_source(self) -> str`
  - `CalendarServiceWiringMixin.has_local_calendar_db(self) -> bool`
  - `CalendarServiceWiringMixin.get_existing_calendar_scope_service(self) -> Any | None`
  - `LocalCalendarService.peek_agenda(self, start_at, end_at, calendar_ids=None, include_scheduled_tasks=True, *, include_provider_tombstones=False) -> CalendarViewResponse`
  - `CalendarScopeService.peek_agenda(self, start_at, end_at, calendar_ids=None, include_scheduled_tasks=True, mode=None) -> CalendarViewResponse`
  - `HomeCalendarUpcomingRow(row_id, item_id, calendar_item_id, title, when_label, badge_label, anchor_date_iso, source_owner)`
  - `HomeCalendarUpcomingState(status, source_mode, rows, total_count, message)`
  - `async def load_home_calendar_upcoming(app: Any, *, now: datetime | None = None, limit: int = 5, days: int = 7) -> HomeCalendarUpcomingState`

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_home_calendar_upcoming.py`**

Create `Tests/Calendar/test_home_calendar_upcoming.py` covering:
1. Fresh profile (`tldw_chatbook_calendar.db` absent, empty `scheduling_service`): `load_home_calendar_upcoming(app)` returns `status="empty"`, `source_mode="local"`, `not db_path.exists()`, and `app._calendar_scope_service is None`.
2. Fresh profile with upcoming Scheduled Task projection (real `SchedulingService` or async stub returning a task due in 2 hours): surfaces the projection (`source_owner="linked_projection"`, `badge_label="Schedule"`, `calendar_item_id=None`) while `not db_path.exists()`.
3. Populated local DB (real `LocalCalendarDB` on `tmp_path` + in-memory variant): surfaces events, dated todos, recurring occurrences, and scheduled-task projections chronologically sorted, capped at `limit=5` with truthful `total_count`.
4. Western-timezone all-day boundary: at `2026-12-21T18:00:00-08:00` (`2026-12-22T02:00:00Z`), a `2026-12-21` all-day event stays included (`when_label="Today (All day)"`), while a timed meeting that ended at `17:00-08:00` is excluded and an in-progress meeting (`17:30-18:30-08:00`) stays included.
5. `server` mode: populated items render with `source_mode="server"`; each of `CalendarRouteDisabledError`, `AuthenticationError`, `CalendarPermissionDenied`, `PolicyDeniedError`, and `RuntimeError("https://secret-token@host")` returns `status="unavailable"` with fixed safe copy and never leaks `"secret-token"` or `"https://"`.
6. Minimal `SimpleNamespace()` stub (no calendar/scheduling attrs): returns `status="empty"` cleanly without raising.
7. AST guard: parses `tldw_chatbook/Home/calendar_upcoming.py` and asserts zero `set_interval` calls and zero `getattr`/`hasattr` calls on `app`-like receivers.

- [ ] **Step 2: Run tests to verify failure**

Run:
```bash
pytest Tests/Calendar/test_home_calendar_upcoming.py -v
```
Expected: FAIL (`ModuleNotFoundError: No module named 'tldw_chatbook.Home.calendar_upcoming'`).

- [ ] **Step 3: Implement `app_calendar_wiring.py` helpers and `peek_agenda` on `LocalCalendarService` & `CalendarScopeService`**

1. In `tldw_chatbook/app_calendar_wiring.py`, extract `get_calendar_active_source(self) -> str` from `_active_source()` inside `_build_calendar_services()`, and add:
```python
    def get_calendar_active_source(self) -> str:
        """Resolve active Calendar runtime source ('local' or 'server') without building services."""
        runtime_state = getattr(
            getattr(self, "runtime_policy", None), "state", None
        )
        active = getattr(runtime_state, "active_source", None)
        if active is None:
            active = getattr(
                getattr(self, "runtime_source_state", None),
                "active_source",
                None,
            )
        if active is None:
            getter = getattr(self, "get_authoritative_runtime_source", None)
            if callable(getter):
                active = getter()
        normalized = str(active or "local").strip().lower()
        return normalized if normalized in {"local", "server"} else "local"

    def get_existing_calendar_scope_service(self) -> Any | None:
        """Return the Calendar scope service only if already initialized."""
        return self._calendar_scope_service

    def has_local_calendar_db(self) -> bool:
        """Return True when the local Calendar DB is open, in-memory, or exists on disk."""
        local_svc = self._local_calendar_service
        if local_svc is not None:
            if getattr(local_svc, "_db", None) is not None or bool(
                getattr(local_svc, "is_memory_db", False)
            ):
                return True
            db_path = getattr(local_svc, "db_path", None)
            if db_path is not None:
                try:
                    return bool(db_path.exists())
                except OSError:
                    return False
        try:
            return (_source_wiring.get_user_data_dir() / "tldw_chatbook_calendar.db").exists()
        except OSError:
            return False
```

2. In `tldw_chatbook/Calendar_Interop/local_calendar_service.py`, add `async def peek_agenda(...)`:
- Calls `self._enforce("calendar.views.list.local")` and `win_start_dt, win_end_dt = validate_query_window(start_at, end_at)`.
- Computes `db_present = self._db is not None or self.is_memory_db or self.db_path.exists()`.
- When `not db_present`: loads only `_load_local_scheduled_projections(win_start_dt, win_end_dt)` when `include_scheduled_tasks` is True, sorts via `_sort_key_for_view_item`, and returns `CalendarViewResponse(start_at=to_utc_iso(win_start_dt), end_at=to_utc_iso(win_end_dt), items=items, partial=bool(warnings), warnings=warnings)` — **never calling `self.db`**.
- When `db_present`: runs the SQLite-only agenda read (using `CalendarViewService(db=self.db, scheduled_tasks_loader=None, author_user_id=self.author_user_id)`) inside `await asyncio.to_thread(...)` when `not self.is_memory_db` (inline when `self.is_memory_db`), then awaits `_load_local_scheduled_projections(win_start_dt, win_end_dt)` on the loop (if `include_scheduled_tasks`), merges + sorts with `_sort_key_for_view_item`, and returns `CalendarViewResponse`.

3. In `tldw_chatbook/Calendar_Interop/calendar_scope_service.py`, add `async def peek_agenda(self, start_at, end_at, calendar_ids=None, include_scheduled_tasks=True, mode=None) -> CalendarViewResponse`:
- Resolves `normalized_mode = self._normalize_mode(mode)`.
- Enforces policy (`calendar.views.list.local` / `calendar.views.list.server`).
- In `"local"` mode: delegates to `service.peek_agenda(...)` if present (else `service.get_agenda(...)`).
- In `"server"` mode: delegates to `service.get_agenda(...)` (clearing `_server_probe_cache` on exception, matching `invoke()`).

- [ ] **Step 4: Create `tldw_chatbook/Home/calendar_upcoming.py`**

Implement:
- `HomeCalendarUpcomingRow` & `HomeCalendarUpcomingState` (frozen dataclasses, `slots=True`).
- `EMPTY_CALENDAR_UPCOMING_MESSAGE = "No upcoming calendar items in the next 7 days."`
- `_sanitize_title(raw: str, max_chars: int = 80) -> str` (collapses `\r`/`\n`/`\t` and control characters, trims cleanly).
- `_badge_for_item(item: Any) -> str` (`"Schedule"` if `source_owner == "linked_projection"`, `"External"` if `source_owner == "provider"`, `"Todo"` if `kind == "todo"`, else `"Event"`).
- `_format_when_label(item: Any, now_local: datetime) -> tuple[str, str]` returning `(when_label, anchor_date_iso)` using `now_local.tzinfo` for `"Today HH:MM"`, `"Today (All day)"`, `"Tomorrow ..."`, or `"Mon Dec 23 ..."`.
- `_item_is_upcoming(item: Any, now_local: datetime, now_utc: datetime, window_end_local: datetime) -> bool` implementing the western-timezone all-day + in-progress timed filter from Spec Section 2.1.
- `_has_any_local_scheduled_items(scheduling_service: Any) -> bool` (async helper inspecting `list_tasks(owner_id=LOCAL_TENANT_ID, ...)`, optional `watchlist_projection`/`briefing_projection`/`dreams_projection` `list_jobs`, and `db.list_automation_definitions`; returns `True` conservatively if a probe fails so real tasks are never hidden).
- `_unavailable_message_for_error(exc: BaseException, source_mode: str) -> str` (strict type-based mapping — zero raw `str(exc)` interpolation).
- `async def load_home_calendar_upcoming(app: Any, *, now: datetime | None = None, limit: int = 5, days: int = 7) -> HomeCalendarUpcomingState` using direct `try ... except AttributeError:` on `app` (zero `getattr`/`hasattr` on `app`).

- [ ] **Step 5: Run Task 1 tests and census check**

Run:
```bash
pytest Tests/Calendar/test_home_calendar_upcoming.py Tests/Architecture/test_app_string_lookup_census.py -v
```
Expected: PASS.

- [ ] **Step 6: Commit Task 1**

```bash
git add tldw_chatbook/app_calendar_wiring.py tldw_chatbook/Calendar_Interop/local_calendar_service.py tldw_chatbook/Calendar_Interop/calendar_scope_service.py tldw_chatbook/Home/calendar_upcoming.py Tests/Calendar/test_home_calendar_upcoming.py
git commit -m "feat(calendar): add DB-free calendar peek contract and Home upcoming loader"
```

---

### Task 2: Cross-Screen Navigation Contract (`Constants.py` & `CalendarScreen.apply_navigation_context`)

**Files:**
- Modify: `tldw_chatbook/Constants.py:90-96`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen.py:225-245`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_runtime.py:120-185`
- Modify: `Tests/Calendar/test_calendar_app_wiring.py`

**Interfaces:**
- Consumes: `CalendarScreen._reselect_item_id`, `_reselect_calendar_item_id`, `_anchor_date`, `_view_mode`, `_filter_state`, `_source_mode_override`, `refresh_calendar`, `CalendarFilterState`.
- Produces:
  - `Constants.CALENDAR_NAV_CONTEXT_ITEM_ID = "item_id"`
  - `Constants.CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID = "calendar_item_id"`
  - `Constants.CALENDAR_NAV_CONTEXT_ANCHOR_DATE = "anchor_date"`
  - `Constants.CALENDAR_NAV_CONTEXT_VIEW_MODE = "view_mode"`
  - `Constants.CALENDAR_NAV_CONTEXT_SOURCE_MODE = "source_mode"`
  - `CalendarScreen.apply_navigation_context(self, context: Mapping[str, Any]) -> None`

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_calendar_app_wiring.py`**

Add tests covering:
1. Pre-mount `apply_navigation_context` (matching `app_navigation.py:986-1050` after `restore_state`): sets `_view_mode="agenda"`, parses `_anchor_date`, clears restored `search_query`/`kind`/`calendar_ids` filters and forces `include_scheduled_tasks=True`, sets `_reselect_item_id` and `_reselect_calendar_item_id`, and does NOT raise or call `refresh_calendar()` while unmounted.
2. Mounted `apply_navigation_context` for a Scheduled Task projection (`item_id="projection:scheduled_task:42"`, `calendar_item_id=None`, `anchor_date="2026-12-23"`): clears filters, sets `include_scheduled_tasks=True`, focuses the projection after refresh completes.
3. Mounted `apply_navigation_context` for a regular event item (`item_id="calendar_item:7"`, `calendar_item_id=7`): resolves selection even when the screen previously had `kind="todo"` and `search_query="unrelated"`.
4. Malformed `anchor_date` / invalid `view_mode` / invalid `source_mode` / non-int `calendar_item_id` (including `bool`) are safely ignored without crashing.

- [ ] **Step 2: Run tests to verify failure**

Run:
```bash
pytest Tests/Calendar/test_calendar_app_wiring.py -k "calendar_navigation_context" -v
```
Expected: FAIL (`ImportError` on `CALENDAR_NAV_CONTEXT_*` / missing `apply_navigation_context`).

- [ ] **Step 3: Add `CALENDAR_NAV_CONTEXT_*` keys and implement `apply_navigation_context`**

1. In `tldw_chatbook/Constants.py` right below `SCHEDULES_NAV_CONTEXT_TASK_ID`:
```python
# Calendar navigation-context contract keys.
CALENDAR_NAV_CONTEXT_ITEM_ID = "item_id"
CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID = "calendar_item_id"
CALENDAR_NAV_CONTEXT_ANCHOR_DATE = "anchor_date"
CALENDAR_NAV_CONTEXT_VIEW_MODE = "view_mode"
CALENDAR_NAV_CONTEXT_SOURCE_MODE = "source_mode"
```
2. In `tldw_chatbook/UI/Calendar/calendar_screen.py`, add:
```python
    def apply_navigation_context(self, context: Mapping[str, Any]) -> None:
        """Apply incoming navigation context (pre-mount or live)."""
        _runtime().apply_navigation_context(self, context)
```
3. In `tldw_chatbook/UI/Calendar/calendar_screen_runtime.py`, implement `apply_navigation_context(screen: CalendarScreen, context: Mapping[str, Any]) -> None`:
- Validates `view_mode` (`"agenda"` or `"week"`), `anchor_date` (`date.fromisoformat`), `source_mode` (`"local"` or `"server"`), `item_id` (non-empty `str`), `calendar_item_id` (positive `int` excluding `bool`).
- When targeting an item (`item_id` or `calendar_item_id`), defaults `view_mode` to `"agenda"` if omitted, resets conflicting `screen._filter_state` fields (`search_query=""`, `kind=None`, `calendar_ids=frozenset()`, `include_scheduled_tasks=True`), and sets `screen._reselect_item_id` / `screen._reselect_calendar_item_id`.
- Only when `screen.is_mounted` is `True`: clears `#calendar-search-input` if present (suppressing `QueryError`), calls `screen._sync_header()`, `screen._sync_pane_visibility()`, `screen._sync_footer_shortcuts()`, and `screen.refresh_calendar()`.

- [ ] **Step 4: Run Task 2 tests**

Run:
```bash
pytest Tests/Calendar/test_calendar_app_wiring.py Tests/UI/test_calendar_screen.py -q
```
Expected: PASS.

- [ ] **Step 5: Commit Task 2**

```bash
git add tldw_chatbook/Constants.py tldw_chatbook/UI/Calendar/calendar_screen.py tldw_chatbook/UI/Calendar/calendar_screen_runtime.py Tests/Calendar/test_calendar_app_wiring.py
git commit -m "feat(calendar): add CALENDAR_NAV_CONTEXT contract and CalendarScreen.apply_navigation_context"
```

---

### Task 3: `HomeCalendarUpcomingWidget`, Home Screen Integration, CSS Tokens & Full Guardrail Verification

**Files:**
- Modify: `tldw_chatbook/css/core/_variables.tcss:150-160`
- Modify: `tldw_chatbook/css/features/_home.tcss`
- Rebuild: `tldw_chatbook/css/tldw_cli_modular.tcss` (via `python tldw_chatbook/css/build_css.py`)
- Create: `tldw_chatbook/Widgets/Home/home_calendar_upcoming.py`
- Modify: `tldw_chatbook/UI/Screens/home_screen.py`
- Create: `Tests/UI/test_home_calendar_upcoming_widget.py`

**Interfaces:**
- Consumes: `HomeCalendarUpcomingRow`, `HomeCalendarUpcomingState`, `load_home_calendar_upcoming` (Task 1); `TAB_CALENDAR`, `CALENDAR_NAV_CONTEXT_*` (Task 2).
- Produces:
  - `HOME_CALENDAR_OPEN_BUTTON_ID = "home-calendar-open-btn"`
  - `HOME_CALENDAR_ROW_PREFIX = "home-calendar-row-"`
  - `HomeCalendarUpcomingWidget(RecomposeCaptureGuard, Vertical)` with `async def sync_state(self, state: HomeCalendarUpcomingState) -> None` and `state` property.
  - `HomeScreen._refresh_home_calendar_upcoming()`, `HomeScreen.on_runtime_source_changed()`, `HomeScreen.handle_runtime_backend_changed()`.

- [ ] **Step 1: Write failing UI & guardrail tests in `Tests/UI/test_home_calendar_upcoming_widget.py`**

Create `Tests/UI/test_home_calendar_upcoming_widget.py` covering:
1. Mounted `HomeScreen` at `120x24` and `120x40` renders `#home-calendar-upcoming` below `#home-triage-grid` without clipping `#home-triage-grid` (`triage_grid.region.height >= 12`) and preserves `HOME_RAIL_SECTION_IDS`.
2. Populated state renders up to 5 rows, header shows count (`Upcoming Calendar · Local (5 of 7)`), user title `"[red]Board [Sync][/red]"` renders literally via `rich.text.Text` with no Rich markup evaluation, and clicking a row emits `NavigateToScreen(TAB_CALENDAR, screen_context={...})` with exact `item_id`, `calendar_item_id`, `anchor_date`, `view_mode="agenda"`, and `source_mode`.
3. Empty state renders quiet empty copy + `#home-calendar-open-btn`; clicking `#home-calendar-open-btn` emits `NavigateToScreen(TAB_CALENDAR, screen_context={CALENDAR_NAV_CONTEXT_SOURCE_MODE: "local"})`.
4. Unavailable `server` state renders redacted message (`Calendar is not enabled on the server.`) + `#home-calendar-open-btn` without error modals or toasts.
5. Runtime source change (`on_runtime_source_changed` / `handle_runtime_backend_changed`) triggers a fresh Calendar load; stale/superseded generation or hidden-screen completion is safely dropped without mutating DOM.
6. AST guard: parses `tldw_chatbook/Widgets/Home/home_calendar_upcoming.py` asserting zero `set_interval` calls and zero `Calendar_Interop` imports; verifies `HomeScreen._home_auto_refresh_tick` never invokes `_refresh_home_calendar_upcoming`.

- [ ] **Step 2: Run tests to verify failure**

Run:
```bash
pytest Tests/UI/test_home_calendar_upcoming_widget.py -v
```
Expected: FAIL (`ModuleNotFoundError` / missing widget).

- [ ] **Step 3: Add `$ds-*` tokens, update `_home.tcss`, and rebuild `tldw_cli_modular.tcss`**

1. In `tldw_chatbook/css/core/_variables.tcss` right below `$ds-home-followup-row-height: 6;`:
```css
$ds-home-calendar-max-height: 8;
$ds-home-calendar-body-max-height: 5;
```
2. Append `#home-calendar-upcoming`, `.home-calendar-header`, `#home-calendar-heading`, `#home-calendar-open-btn`, `#home-calendar-body`, `.home-calendar-row`, `.home-calendar-empty` rules to `tldw_chatbook/css/features/_home.tcss` using exclusively `$ds-*` tokens (including `:focus` rules with `$ds-focus-bg` and `$ds-focus-fg`).
3. Rebuild bundle:
```bash
python tldw_chatbook/css/build_css.py
```

- [ ] **Step 4: Create `tldw_chatbook/Widgets/Home/home_calendar_upcoming.py`**

Implement `HomeCalendarUpcomingWidget(RecomposeCaptureGuard, Vertical)`:
- Textual + stdlib + `rich.text.Text` + `HomeCalendarUpcomingState` / `HomeCalendarUpcomingRow` only (zero `Calendar_Interop` imports).
- Composes compact header (`Static#home-calendar-heading` with `markup=False` + `Button("Open Calendar", id=HOME_CALENDAR_OPEN_BUTTON_ID)`) and `Vertical#home-calendar-body` with initial default loading `Static#home-calendar-status` (`markup=False`, using `HomeCalendarUpcomingState(status="loading", source_mode="local", rows=(), total_count=0, message="Loading upcoming calendar...")`).
- `async def sync_state(self, state: HomeCalendarUpcomingState) -> None` equality-gates updates, updates `#home-calendar-heading` with `layout=False`, and awaits `body.remove_children()` before `await body.mount(...)` (avoiding Textual `DuplicateIds` races), attaching `button.row_payload = row` and `Text(f"{row.when_label}  [{row.badge_label}]  {row.title}")` on each row button.

- [ ] **Step 5: Wire `HomeCalendarUpcomingWidget` into `tldw_chatbook/UI/Screens/home_screen.py`**

- Keep **0** new top-level imports in `home_screen.py`!
- Initialize `self._home_calendar_refresh_gen: int = 0` and `self._home_calendar_state: Any = None` in `HomeScreen.__init__`.
- In `compose_content()`: function-locally import `HomeCalendarUpcomingWidget`, yield `HomeCalendarUpcomingWidget(id="home-calendar-upcoming", classes="ds-panel")` below `triage_grid`.
- In `on_screen_resume()`: call `self._refresh_home_calendar_upcoming()` (plain method guarding `run_worker = getattr(self, "run_worker", None); if not callable(run_worker): return` before calling `run_worker(self._run_home_calendar_upcoming_refresh, exclusive=True, group="home-calendar-upcoming")`).
- Add `on_runtime_source_changed(self, *_args, **_kwargs)` and `async def handle_runtime_backend_changed(self, runtime_backend: str)` calling `self._refresh_home_calendar_upcoming()` when mounted.
- In `_run_home_calendar_upcoming_refresh(self)`: bump `self._home_calendar_refresh_gen`, function-locally import `load_home_calendar_upcoming`, await it on `self.app_instance` (via direct attribute access, zero `getattr(app, ...)`), verify `gen == self._home_calendar_refresh_gen and self.is_mounted and self.is_attached and self.app.screen is self`, store `self._home_calendar_state = state`, and `await widget.sync_state(state)`.
- In `handle_home_button(self, event: Button.Pressed)`: intercept `HOME_CALENDAR_OPEN_BUTTON_ID` and `HOME_CALENDAR_ROW_PREFIX` with `event.stop()` and post `NavigateToScreen(TAB_CALENDAR, screen_context={...})` before falling through to `_activate_home_control()`.

- [ ] **Step 6: Run full targeted & guardrail verification suite**

Run:
```bash
pytest Tests/Calendar/test_home_calendar_upcoming.py Tests/UI/test_home_calendar_upcoming_widget.py Tests/Calendar/test_calendar_app_wiring.py Tests/Home/ Tests/UI/test_home_triage_rail.py Tests/UI/test_home_screen.py Tests/Performance/test_home_hidden_completion.py Tests/App/test_boot_no_feature_db_files.py Tests/Performance/test_screen_preimport_payload_budget.py Tests/Architecture/test_app_string_lookup_census.py Tests/Architecture/test_timer_path_static_update_inventory.py Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py -q
```
And run CI preflight gates:
```bash
python scripts/check_persistent_diagnostic_inventory.py
python scripts/check_timestamp_writers.py
python Tests/lint/ruff_gate.py
python Tests/lint/mypy_gate.py
```
Expected: ALL PASS with zero regressions.

- [ ] **Step 7: Commit Task 3**

```bash
git add tldw_chatbook/css/core/_variables.tcss tldw_chatbook/css/features/_home.tcss tldw_chatbook/css/tldw_cli_modular.tcss tldw_chatbook/Widgets/Home/home_calendar_upcoming.py tldw_chatbook/UI/Screens/home_screen.py Tests/UI/test_home_calendar_upcoming_widget.py
git commit -m "feat(calendar): add Home dashboard upcoming widget and navigation wiring (TASK-47972)"
```
