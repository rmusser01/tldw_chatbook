# Calendar Feature, Interop, and Screen Design

Date: 2026-12-08
Status: Approved in brainstorm (chat); ready for spec review before implementation planning
Compatibility Target: `rmusser01/tldw_server#3019` (`feat(calendar): add local calendar and guarded CalDAV import`, head `14895fcd4630ba9278d544e5e9429e6398c10f41`)
ADR required: yes
ADR path: `backlog/decisions/386-calendar-local-server-interop-and-screen.md`
Reason: Introduces a new local SQLite store (`calendar.local`) registered with `private_sqlite` and `Backup_Recovery`, a new `runtime_policy` domain (`calendar_core` + `calendar_external_sync`), a 33-endpoint `tldw_api` surface aligned to `tldw_server#3019`, and a new top-level shell destination (`Calendar`, `f11`).

---

## 1. Purpose & Scope

Add a local-first, server-compatible Calendar subsystem and keyboard-first TUI destination to `tldw_chatbook` that achieves full contract parity with `tldw_server#3019`:

### In Scope (v1)
- **Dual Local + Server Backend (`Calendar_Interop/`)**: Local SQLite Calendar store (`tldw_chatbook_calendar.db`) + full `tldw_api` client covering all 33 `/api/v1/calendar/*` endpoints + `CalendarScopeService` routing between `local` and `server` modes.
- **Core Calendar Domain**: Calendars, events and dated todos, local recurrence rules (`DAILY`/`WEEKLY`/`MONTHLY`, `INTERVAL`, `COUNT`, `UNTIL`, `WKST`, `BYDAY`, `RDATE`, `EXDATE`), Agenda and Week views, authored annotations, actor-local tag overlays, item context links, copy-to-local, and explicit source ownership (`tldw` / `provider` / `linked_projection`).
- **Scheduled Tasks Integration**: Read-only `linked_projection` rows in Agenda/Week views for local reminders, scheduler projections, and local automations (in local mode) or server scheduled tasks (in server mode), plus reminder handoff (`create_calendar_reminder`) delegating to `SchedulingService` locally or `POST /api/v1/calendar/reminders` on server.
- **Server-Side CalDAV Sync Management**: Full TUI and API support in `server` mode for external CalDAV accounts (add, verify, discover, revoke, delete), bindings (create, list, update, enable, disable, delete), manual sync trigger, sync status, and sync event history. In `local` mode, external CalDAV sync is cleanly capability-gated (`server_required_v1`) while the local schema preserves provider-provenance columns for an additive local-CalDAV follow-up.
- **Dedicated Shell Destination (`UI/Calendar/`)**: Top-level `Calendar` destination (`TAB_CALENDAR = "calendar"`, shortcut `f11`) with Agenda view, Week view, Item Inspector/Editor pane, Filter rail, and Sync view.

### Explicitly Out of Scope (Follow-Up Slices)
- Direct local-mode CalDAV import (SSRF/DNS-pinned HTTPS worker + encrypted local credential store + VEVENT/VTIMEZONE parser) — planned additive follow-up.
- Outbound/two-way CalDAV sync, external VTODO import, native Google/Microsoft/Proton connectors (also out of scope in `tldw_server#3019`).
- Month/Day/Free-busy views and recurring occurrence exception editors (also deferred in `tldw_server#3019`).
- Console Agent tools (`calendar_*` in `ToolCatalogRegistry`), Home dashboard upcoming widget, and Sync v2 local↔server calendar mirroring.

---

## 2. Architecture & Module Layout

```text
tldw_chatbook/
├── tldw_api/
│   ├── calendar_schemas.py          # Pydantic request/response models mirroring PR #3019
│   ├── calendar_client_mixin.py     # 33 async /api/v1/calendar/* methods mixed into TLDWAPIClient
│   ├── client.py                    # Mixes in CalendarClientMixin
│   └── __init__.py                  # Lazy exports for calendar schemas
├── Calendar_Interop/
│   ├── __init__.py
│   ├── constants.py                 # PR #3019 bounds, source owners, roles
│   ├── errors.py                    # Typed CalendarError hierarchy (+ CalendarRouteDisabledError)
│   ├── local_calendar_db.py         # SQLiteStoreKernel store ("calendar.local")
│   ├── recurrence.py                # Pure-stdlib LocalRecurrenceRule & window/occurrence expansion
│   ├── view_service.py              # Agenda/Week expansion + local Scheduled Tasks projections
│   ├── local_calendar_service.py    # Local CRUD, annotations, tag overlays, links, copy, reminders
│   ├── server_calendar_service.py   # Policy-gated server adapter + structured error mapping
│   ├── calendar_scope_service.py    # CalendarBackend (local|server) router + capabilities
│   └── recovery.py                  # Backup_Recovery descriptor for calendar.local
├── UI/
│   └── Calendar/
│       ├── __init__.py
│       ├── calendar_models.py       # Pure view-model dataclasses, filters, selection, week bucketing
│       ├── calendar_widgets.py      # Ownership badge, agenda list, week grid, inspector, filter rail
│       ├── calendar_modals.py       # SafeModalDismissMixin forms (calendar, item, tags, notes, links, reminder, CalDAV)
│       ├── calendar_sync_view.py    # Server CalDAV account/binding/sync-history workbench + local notice
│       └── calendar_screen.py       # CalendarScreen (BaseAppScreen)
└── css/
    └── features/_calendar.tcss      # Screen-owned CSS split -> screen_feature_calendar.tcss
```

### App Service Wiring (Lazy, Zero Startup Cost)
Following `Kanban_Interop`'s pattern in `app.py` and `app_service_wiring.py`:
- Initialize `_server_calendar_service`, `_local_calendar_service`, `_calendar_scope_service` as `None` with `_calendar_services_lock = threading.Lock()`.
- Construct them lazily on first access to `app.calendar_scope_service` / `app.local_calendar_service` / `app.server_calendar_service`.
- Database path: `get_user_data_dir() / "tldw_chatbook_calendar.db"` (never created during app boot; guarded by `Tests/App/test_boot_no_feature_db_files.py`).
- Pass a lazy `scheduling_service_provider` (`lambda: self.scheduling_service` or `None` if unavailable) and active runtime source resolver (`runtime_policy`) into `LocalCalendarService` and `CalendarScopeService`.

---

## 3. Data Model & Local Storage (`LocalCalendarDB`)

### Store Kernel & Operational Registration (ADR-353 & ADR-126)
- `LocalCalendarDB` inherits `SQLiteStoreKernel` directly (not `BaseDB`, since `BaseDB` pins the `"db.base"` private-sqlite owner).
- Decorated with `@declare_store("calendar.local")` and sets `_kernel_sqlite_owner = "calendar.local"`.
- Calls `_init_store_kernel()` and `_join_connection_registry(db_path)` so held per-thread connections close cleanly at quit (`TASK-39117`).
- `_configure_connection` sets `row_factory = sqlite3.Row`, `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL` (file-backed only), `PRAGMA synchronous = NORMAL`, and `isolation_level = None`.
- Initializes schema only in `__init__` — **never inserts default rows on open** so read-only checks and `sqlite_validation.py` remain side-effect-free. An explicit `ensure_default_calendar(timezone=...)` helper on `LocalCalendarService` creates a `"Personal"` calendar on first interactive load/write when zero active calendars exist.
- Operational registrations required for repo governance:
  - `tldw_chatbook/DB/private_sqlite.py`: add `"calendar.local": SQLiteOwnerPolicy(...)`.
  - `tldw_chatbook/Calendar_Interop/recovery.py`: schema descriptor (`recovery_adapters`) for `tldw_chatbook_calendar.db` (schema version `(1,)`).
  - `tldw_chatbook/Backup_Recovery/inventory.py` and `data_groups.py`: register `"calendar.local"`.
  - `tldw_chatbook/Backup_Recovery/sqlite_validation.py`: import `Calendar_Interop.recovery.recovery_adapters`, register it in the adapters list, and add the `elif owner_id == "calendar.local":` schema-version query (`SELECT CAST(value AS INTEGER) FROM local_calendar_schema_meta WHERE key='schema_version'`).

### Schema v1 (Mirrors `tldw_server#3019` `Calendar_DB.py`)
Tables:
1. `local_calendar_schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)` — records `schema_version = "1"`.
2. `calendars`: `id`, `tenant_id` (default `'local'`), `owner_user_id` (default `1`), `org_id`, `name`, `description`, `color`, `timezone` (default `'UTC'`), `visibility` (default `'private'`), `default_reminder_policy_json`, `rbac_policy_ref`, `archived_at`, `created_at`, `updated_at`.
3. `calendar_memberships`: `id`, `calendar_id` (FK `calendars(id) ON DELETE CASCADE`), `principal_type`, `principal_id`, `role`, `created_at`, `updated_at`, unique `(calendar_id, principal_type, principal_id)`.
4. `calendar_items`:
   - Core fields: `id`, `calendar_id` (FK `calendars(id) ON DELETE CASCADE`), `kind` (`'event'|'todo'`), `source_owner` (`'tldw'|'provider'|'linked_projection'`), `provider_owned` (`INTEGER NOT NULL DEFAULT 0`), `title`, `description`, `location`, `start_at`, `end_at`, `due_at`, `timezone`, `all_day` (`INTEGER NOT NULL DEFAULT 0`), `status` (`'confirmed'`), `local_tags_json`, `metadata_json`.
   - Provider-provenance fields (nullable in v1; retained for additive local-CalDAV follow-up): `external_binding_id INTEGER` (no dangling `REFERENCES` clause in schema v1 so `PRAGMA foreign_key_check` passes before external tables exist), `source_uid`, `source_etag`, `source_ctag`, `source_payload_json`, `source_updated_at`, `copied_from_item_id` (FK `calendar_items(id) ON DELETE SET NULL`), `linked_projection_type`, `linked_projection_id`, `deleted_at`, `remote_deleted_at`, `created_at`, `updated_at`.
   - Indexes: `idx_calendar_items_window(calendar_id, start_at, end_at, due_at, deleted_at, remote_deleted_at)`, `idx_calendar_items_external_source(external_binding_id, source_uid)`, `ux_calendar_items_external_source(external_binding_id, source_uid)` (SQLite treats `NULL` pairs as distinct, so local items never collide).
5. `calendar_recurrences`: `id`, `calendar_item_id` (FK `calendar_items(id) ON DELETE CASCADE`), `rrule`, `rdate_json`, `exdate_json`, `timezone`, `created_at`, `updated_at`, indexed by `calendar_item_id`.
6. `calendar_annotations`: `id`, `calendar_item_id` (FK `calendar_items(id) ON DELETE CASCADE`), `author_user_id`, `body`, `tags_json`, `deleted_at`, `created_at`, `updated_at`, indexed by `(calendar_item_id, deleted_at)`.
   - Preserves PR #3019's actor-local tag overlay convention: `set_local_tags` upserts an empty-body (`body = ""`) annotation row; `list_annotations` filters out empty-body rows; view expansion merges `item.local_tags_json` with active tag-overlay rows.
7. `calendar_links`: `id`, `calendar_item_id` (FK `calendar_items(id) ON DELETE CASCADE`), `target_type`, `target_id`, `label`, `url`, `metadata_json`, `created_at`, `updated_at`, indexed by `(calendar_item_id, target_type, target_id)`.

---

## 4. Recurrence, View Expansion & Scheduled Tasks Integration

### Pure-Stdlib Recurrence & Temporal Engine (`recurrence.py`, `view_service.py`)
Implemented with Python 3.12 stdlib (`datetime.fromisoformat`, `zoneinfo.ZoneInfo`) — no `python-dateutil` or `icalendar` dependency required in v1:
- **Bounds** (identical to PR #3019 `constants.py`):
  - `MAX_QUERY_WINDOW_DAYS = 370` — wider query windows raise `CalendarValidationError`.
  - `MAX_EXPANDED_OCCURRENCES = 2000` — reaching the cap retains bounded occurrences, sets `partial = True`, and appends an explicit warning.
- **Local RRULE subset**: `FREQ=DAILY|WEEKLY|MONTHLY`, `INTERVAL` (>= 1), `COUNT`, `UNTIL`, `WKST`, and plain weekly `BYDAY` (`MO..SU`), plus explicit `RDATE` inclusions and `EXDATE` exclusions. Unsupported/complex `BYxxx` clauses (`BYSETPOS`, `BYYEARDAY`, `BYWEEKNO`, ordinal `BYDAY` like `2MO`) are stored verbatim and return a `partial = True` warning during expansion instead of entering unsafe expansion. High-frequency rules seek directly to the query window start rather than iterating from distant `DTSTART`.
- **Temporal fidelity**:
  - All-day items (`all_day=True`) store civil dates (`YYYY-MM-DD`) with exclusive end dates.
  - Timed items preserve stored explicit offsets; naive timestamps resolve against `item.timezone` (falling back to parent calendar's timezone, then `"UTC"`).
  - Newly created local items inherit the selected calendar's timezone when `timezone` is omitted.
- **Occurrence identity**: Non-recurring items use `id = f"calendar_item:{item.id}"`; expanded occurrences use `id = f"calendar_item:{item.id}:occurrence:{occurrence_index}:{start_at}"` with `recurrence_id` and `occurrence_index` populated.

### Views & Read-Only Scheduled Tasks Projections
- **`get_agenda(start_at, end_at, calendar_ids=None, include_scheduled_tasks=True)`**: Expands visible calendars' active items, attaches merged `local_tags` and `links`, appends scheduled-task projections if requested, and sorts chronologically by `(start_at or due_at, id)`.
- **`get_week(week_start, timezone="UTC", calendar_ids=None, include_scheduled_tasks=True)`**: Computes a timezone-aware 7-day `[start, start + 7d)` window in `timezone` and runs the exact same pipeline.
- **Local Scheduled Tasks Projections**:
  - Reads local tasks from `scheduling_service.list_tasks(owner_id="local", include_projections=True)` (reminders + watchlist/briefing/dreams projections) AND local automations from `scheduling_service.db.list_automation_definitions(owner_id="local")` (computing `next_run_at` via `Scheduling.schedule_compute.compute_next_run_at`).
  - Filters out disabled rows and any `server:*`-owned rows.
  - Emits each task whose `next_run_at` lies in `[window_start, window_end)` as a `CalendarViewItem` with `id = f"projection:scheduled_task:{task.id}"`, `kind = "event"`, `source_owner = "linked_projection"`, `read_only_reason = "linked_projection"`, and `link = CalendarViewLink(target_type="scheduled_task", target_id=str(task.id), label=schedule_summary, metadata={"primitive": task_primitive, "source_ref": source_ref})`.
  - If `SchedulingService` is unavailable or raises during projection read, views still succeed with `partial = True` and a warning.
- **Local Reminder Handoff (`create_calendar_reminder`)**:
  - Verifies `calendar_item_id` exists in `LocalCalendarDB`.
  - Delegates to `scheduling_service.create_reminder(payload, owner_id="local")` with `link_type = "calendar_item"` and `link_id = str(calendar_item_id)`.
  - Returns a `CalendarReminderResponse` containing `calendar_item_id`, `scheduled_task`, and `projection` (`source_owner="linked_projection"`, `link_type="calendar_item"`, `link_id=str(calendar_item_id)`, `next_run_at`) matching PR #3019.

---

## 5. `tldw_api` Client, `ServerCalendarService` & `runtime_policy`

### Complete 33-Endpoint API Parity (`tldw_api/calendar_schemas.py` & `calendar_client_mixin.py`)
All 33 routes under `/api/v1/calendar` from PR #3019:
- **Calendars & Memberships (5)**: `POST /calendars`, `GET /calendars`, `POST /calendars/{id}/memberships`, `GET /calendars/{id}/memberships`, `DELETE /calendars/{id}/memberships/{principal_type}/{principal_id}`.
- **Items & Views (5)**: `POST /items`, `PATCH /items/{id}`, `DELETE /items/{id}`, `GET /views/agenda`, `GET /views/week` (passing `calendar_ids` as repeated query parameters `calendar_ids=1&calendar_ids=2`, never comma-joined).
- **Annotations, Tags, Links, Copy, Reminders (8)**: `GET /items/{id}/annotations`, `POST /items/{id}/annotations`, `PUT /items/{id}/local-tags`, `POST /items/{id}/links`, `GET /items/{id}/links`, `DELETE /items/{id}/links/{link_id}`, `POST /items/{id}/copy`, `POST /reminders`.
- **External CalDAV Sync (15)**: `GET /external/accounts`, `POST /external/accounts`, `POST /external/accounts/{id}/verify`, `POST /external/accounts/{id}/discover`, `POST /external/accounts/{id}/revoke`, `DELETE /external/accounts/{id}`, `POST /external/bindings`, `GET /external/accounts/{id}/bindings`, `PATCH /external/bindings/{id}`, `POST /external/bindings/{id}/enable`, `POST /external/bindings/{id}/disable`, `DELETE /external/bindings/{id}`, `GET /external/bindings/{id}/sync-status`, `GET /external/bindings/{id}/sync-events`, `POST /external/bindings/{id}/sync`.

Schema compatibility & boot-budget notes:
- `CalendarClientMixin` uses `from __future__ import annotations` with `if TYPE_CHECKING:` and deferred per-method imports of `calendar_schemas` (plus PEP-562 lazy exports in `tldw_api/__init__.py`) so importing `TLDWAPIClient` incurs **zero additional cold-start cost** (ADR-097).
- Request models use `ConfigDict(extra="forbid")` with PR #3019's exact field length/range validators (`lookback_days`/`lookahead_days` `0..3700`, `sync_interval_minutes` `1..5328000`, `title` `1..500`, `name` `1..200`, etc.).
- PR #3019 exposes no `GET /items/{item_id}` or `PATCH/DELETE /calendars/{id}` endpoints; UI edits hydrate from `CalendarViewItemResponse` (including `metadata.timezone` / `metadata.item_start_at`) and send sparse `PATCH /items/{item_id}` payloads (`exclude_unset=True`), omitting `recurrence` when unchanged so existing server recurrence rules are never clobbered.
- `CalendarReminderCreateRequest` subclasses `ReminderTaskCreateRequest` from `tldw_api/notifications_reminders_schemas.py` with `calendar_item_id: int`.
- `CalendarReminderResponse.scheduled_task` uses a dedicated forward-compatible `CalendarScheduledTaskResponse` (`ConfigDict(extra="allow")`) matching PR #3019's control-plane `ScheduledTask` fields.

### Deterministic Structured Error Translation (`ServerCalendarService`)
Translates `tldw_server#3019`'s `_map_calendar_error` `{detail: {code, message}}` payloads:
- `409` + `code="item_read_only"` → `CalendarReadOnlyError`
- `404` + `code="calendar_not_found"` → `CalendarNotFound` / `CalendarItemNotFound`
- `404` on root/collection/view routes (`/calendars`, `/views/agenda`, `/views/week`, `/external/accounts`) with generic FastAPI `"Not Found"` (no `calendar_not_found` code) → `CalendarRouteDisabledError` ("Calendar API route is disabled on the connected server; add `calendar` to `[API-Routes] enable`")
- `403` (`calendar_permission_denied` or AuthNZ missing `CALENDAR_READ`/`CALENDAR_WRITE`/`CALENDAR_SYNC`/`TASKS_CONTROL`) → `CalendarPermissionDenied`
- `400` (`calendar_validation_error`) / `422` → `CalendarValidationError`
- `429` (`rbac_rate_limit`) → `CalendarRateLimitError` (retryable user-facing notice)

### Runtime Policy & `CalendarScopeService`
- Register `"calendar"` in `runtime_policy/domain_edge_contracts.py` (`authority="local_and_server"`, `source_selector_states=("local", "server")`, `view_model_contract="calendar_source_honest_view_v1"`, `unsupported_local_reason_codes=("not_implemented_locally",)`).
- Register two capabilities in `runtime_policy/registry.py` — adding both `"calendar_core"` and `"calendar_external_sync"` to `FULL_AUDITED_CAPABILITY_IDS` as well as `AUDITED_CAPABILITY_SEEDS` — using canonical policy verbs:
  - `calendar_core` (`SEPARATED_SOURCES`):
    - `calendar.calendars`: `(LIST, CREATE)`
    - `calendar.memberships`: `(LIST, CREATE, DELETE)`
    - `calendar.items`: `(LIST, DETAIL, CREATE, UPDATE, DELETE, LAUNCH)` (`LAUNCH` = copy)
    - `calendar.views`: `(LIST, DETAIL)`
    - `calendar.annotations`: `(LIST, CREATE)`
    - `calendar.local_tags`: `(UPDATE,)`
    - `calendar.links`: `(LIST, CREATE, DELETE)`
    - `calendar.reminders`: `(CREATE,)`
  - `calendar_external_sync` (`REMOTE_ONLY_SOURCES` in v1):
    - `calendar.external_accounts`: `(LIST, CREATE, DELETE, LAUNCH)` (`LAUNCH` = verify/discover/revoke)
    - `calendar.external_bindings`: `(LIST, CREATE, UPDATE, DELETE)` (enable/disable → `UPDATE`)
    - `calendar.external_sync`: `(DETAIL, OBSERVE_LIST, LAUNCH)` (status / events / trigger)
- `CalendarScopeService.get_capabilities(mode)` uses `REQUIRED_UNSUPPORTED_REASON_CODES` from `domain_edge_contracts.py`:
  - `local`: advertises `calendar.external_sync.local` (`reason_code="server_required"`, noting local CalDAV is a planned follow-up) and `calendar.memberships.local` (`reason_code="not_implemented_locally"`, single-user local owner).
  - `server`: live server availability (never caching failed health checks as capabilities, per `Docs/Architecture/server-sync.md`).

---

## 6. Calendar TUI Screen (`UI/Calendar/`), Navigation & Keybindings

### Shell Destination & Route Contract
- `Constants.py`: `TAB_CALENDAR = "calendar"` and `SCHEDULES_NAV_CONTEXT_TASK_ID = "task_id"`.
- `shell_destinations.py`: Add `ShellDestination(destination_id="calendar", label="Calendar", primary_route="calendar", purpose="Local calendars, events, dated todos, scheduled-task projections, and read-only CalDAV imports.", tooltip="Open Calendar agenda, week view, and CalDAV sync.", palette_aliases=("agenda", "caldav", "events", "schedule calendar"), navigation_priority=78)` to `SHELL_DESTINATION_ORDER` and `"calendar": "f11"` to `SHELL_DESTINATION_SHORTCUTS` in lockstep.
- `screen_registry.py`: Register `TAB_CALENDAR` → `tldw_chatbook.UI.Calendar.calendar_screen.CalendarScreen` (`reusable=False`), with `_SCREEN_OWNED_ROUTE_CSS[TAB_CALENDAR] = ("screen_feature_calendar.tcss",)`.
- `css/build_css.py`: Add `"features/_calendar.tcss"` to `CSS_MODULES` and a `ScreenOwnedSplit(modules=("features/_calendar.tcss",), sheets={"calendar": "screen_feature_calendar.tcss"}, prefixes={"calendar": ("calendar",)}, pinned=frozenset())` to `SCREEN_OWNED_SPLITS`, then regenerate bundles via `python tldw_chatbook/css/build_css.py`.
- Update lockstep docs/tests: `Docs/User_Guide/` shortcut reference, `Tests/UI/css_destination_tour.py` (`DESTINATION_BODIES`), and `Tests/UI/test_command_palette_shell_routes.py`.

### Visual Composition & Responsive Layout (ADR-150 & ADR-161)
Composed strictly from `$ds-*` tokens and canonical component classes (`ds-destination-header`, `ds-toolbar`, `ds-panel`, `ds-info-callout`, `sidebar`, `form-*`, `button-group`, `status-*`):
- **Header & Toolbar**: Destination title + source badge (`Local` / `Server`), mode tabs (`Agenda`, `Week`, `Sync`), date-window stepper (`◀ Prev`, `Today`, `Next ▶`), active window & timezone label, and collapsible warning callout when `partial=True` or warnings exist.
- **Three-Pane Body**:
  1. **Filter Rail (left, `sidebar`, collapsible via `f`)**: Calendar checklist + `+ New Calendar`, Source toggles (`Local`, `Provider`, `Scheduled Tasks`), Kind toggles (`Events`, `Todos`), and search/tag filter input (`/`). Auto-collapses to zero width below 110 terminal columns (never a sliver, ADR-150 §2.8).
  2. **Main Temporal / Sync Pane (center)**:
     - **Agenda view**: Chronological date-grouped list (`Today`, `Tomorrow`, `Wed Dec 10`, ...) showing time/All-day pill, title (`markup=False`), calendar label, kind (`Event`/`Todo`), local tags, and ownership badge (`$ds-authority-*` / `$ds-source-role-*`).
     - **Week view**: `HorizontalScroll` strip of 7 day columns (`Mon`–`Sun`, min-width 22 cells per column so narrow 80×24 terminals stay legible without wrapping into slivers), with `h`/`l` (`←`/`→`) column navigation and `j`/`k` (`↑`/`↓`) item navigation.
     - **Sync view**: In `server` mode, manages CalDAV accounts (add, verify, discover, revoke, delete), remote-to-local calendar bindings (bind, toggle enable/disable, edit interval/lookback/lookahead, delete), manual sync trigger, and sync event log. In `local` mode, renders a clear `ds-info-callout` explaining that CalDAV import currently runs via a connected `tldw_server` (local CalDAV planned as a follow-up).
  3. **Item Inspector Pane (right, `ds-panel`, collapsible via `i`)**:
     - Shows title, timing/timezone, recurrence summary, status, description, location, ownership badge, local tags, authored annotations, and attached links.
     - Enforces ownership rules visibly:
       - `tldw`: Edit (`e`), Delete (`d`), Copy (`y`), Tags (`t`), Annotate (`a`), Links (`u`), Add Reminder (`m`).
       - `provider` (`provider_owned=True`): Provider fields rendered read-only (never editable inputs); Copy to Local (`y`), Tags (`t`), Annotate (`a`), Links (`u`), Add Reminder (`m`) active.
       - `linked_projection`: Read-only schedule summary + Open in Schedules (`o`).

### Keybindings & Modal Safety (ADR-299)
Zero collisions; no terminal-convention chords (`ctrl+c/v/x/d/z/a/r/w`); reserved globals (`ctrl+p`, `ctrl+q`, `f1`, `f6`) untouched; `check_action` gates every context-dependent key so footer hints stay 1:1 truthful:
- **Navigation & View**: `j`/`k` (`↑`/`↓`) move item selection; `h`/`l` (`←`/`→`) switch day column in Week view; `[` / `]` previous/next window; `g` jump to Today; `1` Agenda, `2` Week, `3` Sync; `f` toggle filter rail; `i` toggle inspector; `/` focus filter; `r` refresh; `s` switch Local/Server view scope (advertised and active only when a server is configured; never mutates global `RuntimeSourceState`; screen resets cleanly on global `RuntimeIdentity` flips).
- **Item Actions**: `n` new event/todo; `c` new calendar; `e` edit local item (hydrates from `CalendarViewItemResponse` and sends sparse `PATCH` without clobbering unchanged `recurrence`; on a recurring occurrence with `occurrence_index is not None`, locks `start_at`/`end_at`/`due_at`/`all_day`/`kind` with `$ds-disabled-bg` + `$ds-text-disabled-readable` and patches series text/context only, matching PR #3019); `d` delete local item (confirmation dialog); `y` copy item to local calendar; `a` add annotation; `t` edit local tags; `u` manage links; `m` create reminder handoff; `o` open internal linked target (`scheduled_task` → `TAB_SCHEDULES`, adding a lightweight `apply_navigation_context` hook on `SchedulesWorkbench` to highlight `SCHEDULES_NAV_CONTEXT_TASK_ID` when present; `note` → `TAB_LIBRARY` notes mode; `media` → `TAB_LIBRARY` media source; `conversation` → `TAB_LIBRARY` conversation).
- **Modals**: All modals (`CalendarCreateModal`, `CalendarItemModal`, `CalendarTagsModal`, `CalendarAnnotationModal`, `CalendarLinksModal`, `CalendarReminderModal`, `CalDavAccountModal`, `CalDavBindingModal`) inherit `(SafeModalDismissMixin, ModalScreen[...])`, support Escape/backdrop safe cancel, bind `ctrl+s` for visible Save inside focused form editors (unbound outside editors), and answer `confirm_quit` via `confirm_quit_discarding_edits` when dirty.
- **Workers & Timers**: Action-driven `@work(exclusive=True)` refresh and named mutation workers; zero repeating `set_interval` timers.

---

## 7. Security & Privacy Controls

1. **Zero CalDAV Credential Storage/Logging in Chatbook**: Password/token inputs use `Input(password=True)`, validate `server_url.startswith("https://")` client-side (and warn if the connected `tldw_server` base URL is plain HTTP on a non-loopback host), post directly over `TLDWAPIClient` (which refuses redirects so `X-API-KEY` never leaks), clear in-memory input values on modal dismiss, and never log or persist secrets.
2. **Rich Markup Injection Prevention**: Every user-supplied or provider-imported string renders with `markup=False` (or `rich.markup.escape`).
3. **Safe Link Dispatch**: `o` navigates only to whitelisted internal app targets (`scheduled_task`, `note`, `media`, `conversation`); external `CalendarLink.url` values display as safe `markup=False` text and are never passed to OS URL launchers.
4. **Parameterized SQL & Boundary Validation**: Parameterized queries only in `LocalCalendarDB`; strict Pydantic schema validation matching PR #3019 limits.

---

## 8. Verification Strategy

Targeted test suites (no unrequested full-repo sweep):
1. **`Tests/Calendar/test_local_calendar_db.py`**: Schema creation, `PRAGMA foreign_key_check`, side-effect-free open, CRUD, soft delete, empty-body tag overlays vs authored annotations, links, `SQLiteStoreKernel` `BaseException` rollback, and `Backup_Recovery` descriptor round-trip.
2. **`Tests/Calendar/test_calendar_recurrence_and_views.py`**: `DAILY`/`WEEKLY`/`MONTHLY`, `INTERVAL`/`COUNT`/`UNTIL`/`WKST`/`BYDAY`, `RDATE`/`EXDATE`, DST & all-day civil dates, 370-day window rejection, 2,000-occurrence partial cap, complex `BYxxx` partial warning, local `SchedulingService` reminder + automation projections, and local reminder handoff.
3. **`Tests/Calendar/test_calendar_server_and_scope.py`**: Golden PR #3019 JSON fixtures (`Tests/Calendar/fixtures/`) + mocked `httpx` tests covering all 33 `TLDWAPIClient` methods, repeated `calendar_ids` query params, exact structured error translation (`item_read_only`, `calendar_not_found`, `CalendarRouteDisabledError`, `calendar_permission_denied`, `429`), `runtime_policy` gates, and local capability advertisements.
4. **`Tests/UI/test_calendar_screen.py`**: Textual Pilot tests covering Agenda/Week/Sync views, provider read-only enforcement + Copy to Local, recurring occurrence edit lock, `SafeModalDismissMixin` + `ctrl+s` + `confirm_quit_discarding_edits`, ADR-299 footer-hint truthfulness, narrow 80×24 collapse behavior, and internal `o` deep-links.
5. **Repo Governance Guards**:
   - `Tests/UI/test_design_token_governance.py`
   - `Tests/UI/test_css_bundle_sync_guard.py`
   - `Tests/UI/test_non_obscuring_focus_contract.py`
   - `Tests/UI/test_command_palette_shell_routes.py`
   - `Tests/UI/css_destination_tour.py`
   - `Tests/Docs/test_user_guide_contract.py`
   - `Tests/App/test_boot_no_feature_db_files.py`
   - `Tests/DB/test_private_sqlite_interop_owners.py` & `Tests/DB/test_feature_store_lazy_open.py`
   - `Tests/Backup_Recovery/test_operational_owners.py` & `Tests/Backup_Recovery/test_lazy_default_owner_discovery.py`
   - `Tests/Architecture/test_participants_public_names.py` & `Tests/Architecture/test_quit_flow_prompt_choke_point.py`
