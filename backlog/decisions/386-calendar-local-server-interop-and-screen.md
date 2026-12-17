# ADR-386: Calendar Local/Server Interop, Storage, and Shell Destination

Status: Accepted 2026-12-08 (user-approved design; implementation pending)
Date: 2026-12-08
Renumbering-Provenance: Originally drafted as ADR-361, then ADR-383; renumbered to ADR-386 under the 2026-10-25 oldest-Date ownership rule because `383-console-audio-notifications.md` (2026-12-05) owns ADR-383.
Spec: [Calendar Feature Design](../../Docs/superpowers/specs/2026-12-08-calendar-feature-design.md)
Plan: [Calendar Feature Implementation Plan](../../Docs/superpowers/plans/2026-12-08-calendar-feature.md)
Reference Compatibility Target: `rmusser01/tldw_server#3019` (`feat(calendar): add local calendar and guarded CalDAV import`, commit `14895fcd4630ba9278d544e5e9429e6398c10f41`)
Preserves: [ADR-126](126-complete-local-backup-and-recovery.md), [ADR-150](150-design-token-system-and-design-language.md), [ADR-152](152-roleplay-mode-keys-single-letters-nav-layer-reserved.md), [ADR-161](161-component-pattern-library.md), [ADR-291](291-local-server-hybrid-scheduled-tasks.md), [ADR-299](299-tui-keybinding-and-footer-hint-conventions.md), [ADR-353](353-sqlite-store-kernel.md)

## Context

`tldw_server#3019` introduces a local-first Calendar module mounted opt-in under `/api/v1/calendar` (33 endpoints) with calendars, memberships, events and dated todos, recurrence expansion, Agenda and Week views, annotations, actor-local tag overlays, item context links, copy-to-local, reminder handoff into Scheduled Tasks, read-only Scheduled Tasks projections, and guarded read-only CalDAV VEVENT import.

Chatbook needs a first-class Calendar subsystem and TUI destination that works offline/local-first without a server, interoperates seamlessly with a companion `tldw_server` carrying PR #3019, and preserves Chatbook's storage, backup/recovery, runtime-policy, design-token, and keybinding governance contracts.

## Decision

1. **Dual local + server scope behind `CalendarScopeService` (`Calendar_Interop/`).**
   Mirror `Kanban_Interop/` with a dedicated `Calendar_Interop/` package containing `LocalCalendarDB`, `LocalCalendarService`, `ServerCalendarService`, `CalendarScopeService`, pure-stdlib recurrence/view expansion (`recurrence.py`, `view_service.py`), and `recovery.py`. Wire `app.calendar_scope_service` lazily on `TldwCli` (zero startup import or DB-creation cost until first access). When `mode=None`, resolve from the active `RuntimeSourceState` (`local` when offline/local-first, `server` when server-active).

2. **Dedicated standalone SQLite store (`calendar.local`) using `SQLiteStoreKernel` (ADR-353).**
   Persist local Calendar state in `<user_data>/tldw_chatbook_calendar.db` (owner `"calendar.local"`), completely separate from `ScheduledTasksDB` to preserve PR #3019's Calendar ↔ Scheduled Tasks boundary. `LocalCalendarDB` inherits `SQLiteStoreKernel` directly (not `BaseDB`, avoiding `"db.base"` owner mismatch), calls `_join_connection_registry(db_path)` for quit-time idle close, registers with `DB/private_sqlite.py` and `Backup_Recovery/` (`inventory.py`, `data_groups.py`, `sqlite_validation.py`, `Calendar_Interop/recovery.py`), and performs schema-only initialization on open (no side-effect row seeding in `__init__`).
   - Schema v1 mirrors PR #3019's `calendars`, `calendar_memberships`, `calendar_items`, `calendar_recurrences`, `calendar_annotations`, and `calendar_links` tables.
   - `calendar_items` retains PR #3019's provider-provenance columns (`source_owner`, `provider_owned`, `external_binding_id`, `source_uid`, `source_etag`, `source_ctag`, `source_payload_json`, `source_updated_at`, `remote_deleted_at`) without a dangling foreign key to `external_calendar_bindings` so `PRAGMA foreign_key_check` passes in v1 and a follow-up local CalDAV slice is purely additive.
   - Actor-local tag overlays follow PR #3019's exact storage convention: empty-body (`body=""`) rows in `calendar_annotations`, merged in views and excluded from authored annotation listings.

3. **Pure-stdlib recurrence & view engine + read-only Scheduled Tasks projections.**
   Implement PR #3019's recurrence and Agenda/Week expansion rules (`FREQ=DAILY|WEEKLY|MONTHLY`, `INTERVAL`, `COUNT`, `UNTIL`, `WKST`, plain `BYDAY`, `RDATE`/`EXDATE`, 370-day query window ceiling, 2,000-occurrence cap with `partial=True` warnings, civil all-day dates, and explicit offset preservation) using Python 3.12 stdlib (`datetime.fromisoformat`, `zoneinfo.ZoneInfo`) with no new third-party dependencies.
   - Local views project enabled local `ReminderTask`s, local scheduler projections, and local `AutomationDefinition`s as read-only `linked_projection` items (`id="projection:scheduled_task:<id>"`).
   - Local reminder handoff delegates to `SchedulingService.create_reminder(..., owner_id="local")` with `link_type="calendar_item"` and `link_id=str(calendar_item_id)`.

4. **Server-side CalDAV in v1; local CalDAV as an additive follow-up.**
   Cover all 33 `/api/v1/calendar/*` endpoints in `tldw_api/calendar_schemas.py` and `tldw_api/calendar_client_mixin.py` (mixed into `TLDWAPIClient`), translating PR #3019's exact structured error codes (`item_read_only` 409, `calendar_not_found` 404, `calendar_permission_denied` 403, `calendar_validation_error` 400, plus generic 404 → `CalendarRouteDisabledError` on root/collection/view routes).
   - Register two `runtime_policy` capabilities under domain `"calendar"` (`FULL_AUDITED_CAPABILITY_IDS` + `AUDITED_CAPABILITY_SEEDS`) using canonical policy action verbs: `calendar_core` (`SEPARATED_SOURCES`) and `calendar_external_sync` (`REMOTE_ONLY_SOURCES` in v1).
   - Local mode advertises `calendar.external_sync.local` (`reason_code="server_required"`) and `calendar.memberships.local` (`reason_code="not_implemented_locally"`) using `REQUIRED_UNSUPPORTED_REASON_CODES` from `domain_edge_contracts.py`.
   - Server-mode CalDAV credential inputs are password-masked, require `https://` `server_url` client-side, travel directly to `tldw_server`, and are never stored or logged by Chatbook.

5. **New top-level Shell Destination (`Calendar`, `f11`) in `UI/Calendar/`.**
   Register `TAB_CALENDAR = "calendar"` in `Constants.py`, `SHELL_DESTINATION_ORDER`, `SHELL_DESTINATION_SHORTCUTS["calendar"] = "f11"`, and `screen_registry.py` (`reusable=False`, action-driven refresh with no repeating timers) with a screen-owned CSS split (`features/_calendar.tcss` → `screen_feature_calendar.tcss`) built strictly from `$ds-*` tokens and canonical component patterns (ADR-150 / ADR-161).
   - Surface Agenda, Week, Item Inspector/Editor, and CalDAV Sync views with explicit ownership badges (`tldw`, `provider` read-only, `linked_projection` read-only), PR #3019's occurrence series-text edit lock, non-colliding single-letter bindings with truthful `check_action` footer hints (ADR-299), `SafeModalDismissMixin` + `confirm_quit_discarding_edits` on all form modals, and internal-only `o` deep-link dispatch.

## Alternatives Considered

- **Store Calendar tables inside `ScheduledTasksDB`**: Rejected because it violates PR #3019's explicit Calendar ↔ Scheduled Tasks module boundary, couples Calendar migrations to the active scheduler tick DB, and complicates future local CalDAV isolation.
- **Server-only Calendar screen (no local SQLite store)**: Rejected because Chatbook is local-first and users without a running `tldw_server` should still be able to manage calendars, events, dated todos, recurrence, and local scheduled-task projections offline.
- **Ship local CalDAV import in v1 alongside server CalDAV**: Deferred to a follow-up slice to keep v1 focused while keeping the local schema and policy boundaries cleanly prepared for additive local CalDAV support.
- **Embed Calendar as a tab inside `SchedulesWorkbench`**: Rejected because Calendar is a distinct temporal planning and external-event context surface (PR #3019 explicitly separates Calendar from the Scheduled Tasks automation workbench).

## Consequences

- **Positive**: 1:1 wire and behavioral compatibility with `tldw_server#3019`, offline/local-first usability, zero startup overhead, full ADR-126/150/161/299/353 compliance, and zero new third-party dependencies.
- **Trade-offs**: Adds one new operational SQLite owner (`calendar.local`) across `private_sqlite` and `Backup_Recovery`, adds a 17th shell destination (`f11`) requiring lockstep User Guide and shell-route test updates, and defers local-mode CalDAV import, Console agent tools, Home widgets, and Sync v2 mirroring to explicit follow-up slices.
