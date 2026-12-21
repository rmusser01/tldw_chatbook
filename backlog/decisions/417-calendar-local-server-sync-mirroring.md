# ADR-417: Calendar Local-Server Sync Mirroring (Sync v2)

- **Status:** Accepted 2026-12-21 (design approved; implementation pending)
- **Date:** 2026-12-21
- **Task:** `TASK-47973`
- **Related ADRs:** ADR-008 (`008-sync-v2-client-m1-contract-alignment.md`), ADR-377 (`377-production-sync-owner-transactions.md`), ADR-386 (`386-calendar-local-server-interop-and-screen.md`), ADR-399 (`399-settings-sync-recovery.md`), ADR-415 (Local CalDAV import)

## Context

ADR-386 introduced Calendar v1 with `SEPARATED_SOURCES` (`calendar.local` SQLite DB and companion `tldw_server` `/api/v1/calendar/*`), leaving users who edit calendars offline without a safe way to synchronize local and server calendars.

Three concrete repository and server constraints shape local-server mirroring:

1. **`tldw_server#3019` REST contract:** `/api/v1/calendar/*` exposes `GET/POST /calendars`, `POST/PATCH/DELETE /items`, `GET /views/agenda` (capped at 370 days / 2,000 occurrences with `partial=True`), `PUT /items/{id}/local-tags`, `GET/POST /items/{id}/annotations`, and `GET/POST/DELETE /items/{id}/links`. It does **not** expose `GET /items/{id}`, `updated_since` delta cursors, optimistic concurrency `etag`s, `PATCH/DELETE /calendars/{id}`, or a `calendar` domain on `/api/v1/sync/v2/*`. Furthermore, `CalendarViewItemResponse` omits `updated_at`, `timezone`, and raw `recurrence` (`rrule`/`rdate`/`exdate`).
2. **Schema & ratchet hygiene:** `LocalCalendarDB` (`calendar.local`) has an independent v1→v2 migration in progress for local CalDAV import (ADR-415), and `Sync_Interop/sync_state_repository.py` (`runtime.sync_state`, schema v9) is pinned at its exact module-size ratchet (`4,172` LOC). Both `tldw_chatbook_calendar.db` and `tldw_chatbook_sync_state.db` are in `LAZY_FEATURE_DB_FILENAMES` and must never be created during cold boot.
3. **Review-first conflict philosophy (ADR-377 / ADR-399):** Silent last-write-wins overwrites and silent title/name/native-ID adoption are forbidden. Provider-owned CalDAV items (`source_owner="provider"`) and read-only Scheduled Task projections (`source_owner="linked_projection"`) must never overwrite remote authoritative sources or duplicate across sync cycles.

## Decision

### 1. Storage & Durability Boundary (Zero Schema Churn)

Calendar local-server mirroring lives in `tldw_chatbook/Calendar_Interop/` (`calendar_mirror_models.py`, `calendar_mirror_store.py`, `calendar_mirror_service.py`) and reuses `SyncStateRepository`'s **existing** public tables in `tldw_chatbook_sync_state.db` (schema v9) without modifying `sync_state_repository.py` or `LocalCalendarDB` schemas:

- **Immutable 1:1 Identity Bindings (`sync_identity_mappings`):** Append-once rows scoped by `(source_authority, server_profile_id, authenticated_principal_id, workspace_scope, domain="calendar", entity_type)` for `entity_type in {"calendar", "item", "link", "annotation"}`. Unmapped rows are never silently adopted by title, name, or matching integer ID.
- **Mutable Three-Way Baselines (`remote_pull_cursors`, `remote_collection="calendar_mirror_baselines"`):** Upserted JSON map storing canonical SHA-256 baseline digests (`item_digest`, `overlay_digest`, `anchor_start`, `anchor_end`, `recurring_push_only`, `deleted`) for each mapped entity.
- **Durable Crash-Resume Apply Journal (`remote_pull_cursors`, `remote_collection="calendar_mirror_journal"`):** Upserted JSON journal storing `run_id`, scope, scanned window, and ordered steps (`pending` → `in_progress` → `done`) with pre-generated `correlation_uuid` tokens for every create step.
- **User-Facing Conflict Reviews (`sync_v2_conflict_reviews`):** Open and resolved conflict rows (`domain="calendar"`) supporting `open`, `keep-local`, `accept-remote`, `duplicate-fork`, and `defer-later`, unifying Calendar conflicts with Settings → Sync Recovery.
- **Audit Reports (`mirror_reports`):** Persisted preview and apply summaries.

### 2. Three-Way Reconciliation & Ownership Contract

- **Ownership filter:** Only `source_owner == "tldw"` (and `provider_owned=False`) items and non-archived `tldw` calendars participate in bidirectional mirroring. `provider`-owned CalDAV items and `linked_projection` Scheduled Tasks are strictly excluded and counted in `plan.skipped`.
- **Bounded scan window:** Mirror previews scan a configurable window defaulting to `[now - 30 days, now + 335 days)` (365 days, strictly within the server's 370-day ceiling).
- **Canonical payload digests:** Computed over normalized, server-visible fields (`kind`, `title`, `description`, `location`, `start_at`, `end_at`, `due_at`, `all_day`, `status`) and separately over overlays (`local_tags`, canonical links, canonical append-only annotations), excluding volatile/client-only fields (`updated_at`, `metadata["tldw_mirror_uuid"]`).
- **Three-way conflict detection (review-first):**
  - One side changed vs baseline → directional update (`push_update` or `pull_update`).
  - Both sides changed divergently (`local != baseline`, `remote != baseline`, `local != remote`) → `both_modified` conflict (never auto-resolved).
  - Convergent identical edits (`local == remote != baseline`) → baseline advances cleanly without mutation.
  - Delete vs modify (`local_deleted_remote_modified`, `remote_deleted_local_modified`) → surfaced as explicit conflict.
  - **Partial-window & out-of-window delete safety:** Whenever `remote_agenda.partial` is `True` (server hit its 2,000-occurrence cap) OR a mapped item's anchor falls outside the scanned window, remote-missing deletions are automatically suppressed with an explicit warning.
- **Recurring series safety:** Local `tldw` recurring items (`recurrence is not None`) may be pushed once on create (`POST /items` with `recurrence`) and recorded as `recurring_push_only`. Server-side recurring occurrences returned by `/views/agenda` (which omit raw `rrule`) are skipped with an explicit preview notice rather than mangling or duplicating series.

### 3. Crash-Resume & Deduplication Protocol

- Before executing any `push_create` or `pull_create`, the executor records a pre-generated `correlation_uuid` in the journal step and stamps `metadata["tldw_mirror_uuid"] = correlation_uuid` on the created item payload.
- Each step transitions `pending` → `in_progress` (flushed to `sync_state.db`) → execute mutation → bind identity mapping + update baseline digest + resolve conflict row → `done` (flushed to `sync_state.db`).
- On `resume_pending_journal()`, completed steps are skipped. For an interrupted `in_progress` create step, the executor first scans the destination for an item carrying `metadata["tldw_mirror_uuid"] == step.correlation_uuid` and binds that existing ID instead of issuing a duplicate create.

### 4. Runtime Policy Boundary, Lazy Wiring & Review-First UI Surface

- **Runtime policy boundary (matching `Sync_Interop` / ADR-377):** Because `ServicePolicyEnforcer` requires `active_source == required_source`, calling both `LocalCalendarService` (`*.local`) and `ServerCalendarService` (`*.server`) through the live enforcer deadlocks with `wrong_source`. `CalendarMirrorService` therefore enforces `sync.v2.dry_run.server` on `preview()` and `sync.v2.push.server` on `apply()` / `resume_pending_journal()` (requiring `active_source == "server"` + configured/reachable/authenticated server — never bypassing `ServicePolicyEnforcer`), accesses the local replica directly through `LocalCalendarDB` (the owner store, including a read-only `list_items_for_mirror` query that surfaces soft-deleted mapped rows), and performs remote `/api/v1/calendar/*` calls through `ServerCalendarService`.
- `CalendarServiceWiringMixin` (`app_calendar_wiring.py`) exposes a lazy `calendar_mirror_service` property; cold boot creates neither `tldw_chatbook_calendar.db` nor `tldw_chatbook_sync_state.db`.
- F11 Calendar exposes an explicit `M` (`shift+m`, `"Mirror"`) action gated via `check_action` when a companion server is configured, opening a lazily-imported `CalendarMirrorModal` showing preview counts, warnings, crash-resume prompts, per-conflict resolution selectors (defaulting to `"defer-later"`), an honest local-mode notice if opened before switching to Server mode (`s`), and an explicit `Apply` button.

## Alternatives Considered

1. **Add mirror mapping/journal tables directly to `LocalCalendarDB` (v2/v3):** Rejected because it collides with ADR-415's local CalDAV schema migration, requires `Backup_Recovery` `_SCHEMA` updates, and splits Calendar conflicts away from `sync_v2_conflict_reviews`.
2. **Generic Sync v2 envelope adapter (`/api/v1/sync/v2/*`):** Rejected for this slice because `tldw_server#3019` does not yet register a `calendar` domain on `/api/v1/sync/v2/*`. Once `tldw_server` adds native calendar Sync v2 envelopes, this service's identity mappings and conflict reviews remain directly compatible.
3. **Last-write-wins timestamp reconciliation:** Rejected because `CalendarViewItemResponse` omits `updated_at`, wall clocks drift across devices, and silent overwrites violate Chatbook's review-first sync policy.

## Consequences

- **Positive:** Works immediately against unmodified `tldw_server#3019`, zero schema conflicts with ADR-415, zero growth to ratcheted `sync_state_repository.py`, unified conflict review with Settings → Sync Recovery, and crash-safe deduplication via `tldw_mirror_uuid`.
- **Trade-offs:** Server-side recurring series edits and calendar renames/deletes remain explicitly skipped until `tldw_server` adds `GET /items/{id}` (with `recurrence`) and `PATCH/DELETE /calendars/{id}`.
