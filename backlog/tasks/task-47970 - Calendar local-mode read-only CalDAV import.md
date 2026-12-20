---
id: TASK-47970
title: 'Calendar: local-mode read-only CalDAV import'
status: Done
assignee: []
created_date: '2026-12-20 11:55'
updated_date: '2026-12-20 14:15'
labels:
  - calendar
  - security
  - interop
dependencies: []
priority: high
references:
  - backlog/decisions/386-calendar-local-server-interop-and-screen.md
  - backlog/decisions/414-calendar-local-caldav-import.md
  - Docs/superpowers/specs/2026-12-20-calendar-local-caldav-design.md
  - Docs/superpowers/plans/2026-12-20-calendar-local-caldav.md
  - tldw_chatbook/Calendar_Interop/caldav_egress.py
  - tldw_chatbook/Calendar_Interop/caldav_credentials.py
  - tldw_chatbook/Calendar_Interop/caldav_protocol.py
  - tldw_chatbook/Calendar_Interop/local_caldav_sync.py
  - tldw_chatbook/Calendar_Interop/calendar_config.py
  - tldw_chatbook/Calendar_Interop/local_calendar_db.py
  - tldw_chatbook/Calendar_Interop/local_calendar_service.py
  - tldw_chatbook/Calendar_Interop/calendar_scope_service.py
  - tldw_chatbook/Utils/egress.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4193 shipped Calendar v1 (ADR-386) with full server-mode CalDAV management and reserved provider-provenance columns in `LocalCalendarDB`, while gating `calendar_external_sync` as `server_required` in `local` mode. Users operating Chatbook offline or without a companion `tldw_server` should be able to connect read-only CalDAV calendars directly in `local` mode with the same SSRF protections, encrypted credential hygiene, VEVENT/VTIMEZONE parsing, and ownership semantics (`provider_owned=True`, read-only imported items, copy-to-local editable workflow) established for `tldw_server#3019` parity.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Users in `local` Calendar mode can create, verify, discover, revoke, and delete external CalDAV accounts and create, update, enable, disable, delete, and manually sync read-only bindings through the existing Calendar Sync view (`3`) and `CalendarScopeService`.
- [x] #2 Outbound CalDAV requests enforce guarded HTTPS/SSRF validation (rejecting non-HTTPS unless explicitly allowed, blocking cloud metadata and untrusted private/loopback targets, stripping credentials across cross-origin redirects, and bounding response size and timeouts).
- [x] #3 CalDAV credentials (password/token) are stored encrypted at rest via Chatbook's keyring/encrypted secret store, never persisted in plaintext SQLite or config, never logged or surfaced in UI metadata, and cleanly cleared on revoke or account deletion.
- [x] #4 Local CalDAV import parses `VEVENT` and `VTIMEZONE` payloads safely (defused XML + bounded iCalendar parsing), upserts provider-owned read-only items with etag/ctag change tracking, marks remotely vanished items with `remote_deleted_at`, and records sync status and sync event history.
- [x] #5 `calendar_external_sync` in `runtime_policy` and `CalendarScopeService` reflects local availability accurately, with ADR coverage documenting storage/schema migration, credential/backup boundary, and SSRF policy.
- [x] #6 Automated unit, security (SSRF/XXE/credential redaction), storage migration, and TUI tests pass with zero startup DB creation and within all ADR-097/ADR-126/ADR-299/ruff/preflight gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Implemented per ADR-414 (`backlog/decisions/414-calendar-local-caldav-import.md`) and design spec (`Docs/superpowers/specs/2026-12-20-calendar-local-caldav-design.md`) on branch `feat/calendar-local-caldav` with zero new third-party dependencies.
- Guarded CalDAV SSRF/egress (`caldav_egress.py`), fail-closed OS keyring credential store (`caldav_credentials.py`), pure WebDAV/CalDAV + bounded RFC 5545 `VEVENT`/`VTIMEZONE` parser (`caldav_protocol.py`), and `LocalCalDavSyncService` (`local_caldav_sync.py`) + `calendar_config.py`.
- Migrated `LocalCalendarDB` (`SCHEMA_VERSION = 2`) with `external_calendar_accounts`, `external_calendar_bindings`, and `calendar_sync_events`, retaining v1/v2 validation in `Calendar_Interop/recovery.py`.
- Wired full ADR-126 `Backup_Recovery` `include`/`exclude`, `replace`, and `rollback` credential handling for `calendar.local` (`credential_policies.py`, `credentials.py`, `journal.py`, `rollback_credentials.py`).
- Flipped `calendar_external_sync` to `SEPARATED_SOURCES` (with `UPDATE` on `calendar.external_accounts`) in `runtime_policy/registry.py`, enabled local-mode `CalendarSyncView`, `CalDavReauthModal`, and zero-timer opt-in overdue sync-on-open (`[calendar] auto_sync_caldav_on_open = false`).
<!-- SECTION:NOTES:END -->
