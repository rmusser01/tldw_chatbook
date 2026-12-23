---
id: TASK-48349
title: Extract Logs application logic into an app-free host service
status: Done
assignee: []
created_date: '2026-12-23 00:00'
updated_date: '2026-12-23 00:00'
labels:
  - architecture
  - ratatui
  - logs
dependencies: []
priority: medium
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - backlog/decisions/250-application-services-bundle.md
  - tldw_chatbook/Utils/logs_service.py
  - tldw_chatbook/UI/Logs_Window.py
  - tldw_chatbook/UI/Screens/logs_screen.py
  - tldw_chatbook/app_services.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-385 Rule 5 moves each destination from Textual to ratatui in five steps, starting with Logs because it has no `DB/` imports and few side effects (`UI/Logs_Window.py`, 831 lines behind the 105-line `UI/Screens/logs_screen.py`). Step 1 requires Logs' application logic — bounded record buffer and incremental level counts, mount seed/backfill splicing, level/text/regex filtering, pause and pending-count tracking, capped visible projection, honest status-line and header-health accounting, rendered error-row navigation, Copy visible / Copy all payload building, and batched config filter persistence — to live in an ADR-250 service that holds no `app` and imports no Textual, with unit tests that drive it without a Textual application.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Logs application logic lives in an app-free, Textual-free service (`tldw_chatbook/Utils/logs_service.py`) wired into `ApplicationServices.platform.logs_service` (ADR-250) with no `app` reference held
- [x] #2 `UI/Logs_Window.py` delegates state, filtering, counts, status/header projections, error-row navigation, copy payloads, and filter-state persistence to `LogsViewService` while keeping all existing Logs UI tests green
- [x] #3 `tldw_chatbook/app.py` reads `MAX_LOG_RECORDS` from `Utils/logs_service.py` instead of importing `UI/Logs_Window.py` at boot, keeping boot module residency neutral (ADR-097)
- [x] #4 Textual-free unit tests drive every Logs service capability (filtering, regex cache/fallback, incremental counts + eviction, mount seed + backfill splice, pause/resume, render cap + status honesty, error navigation, Copy visible / Copy all, saved-filter restore/persist/no-op/in-flight dirty semantics) without a Textual App, plus an import guard proving `Utils/logs_service.py` imports without Textual
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: N/A (direct implementation of accepted ADR-385 Rule 5 Step 1 and ADR-250)
Reason: Extracts Logs application logic into an app-free ADR-250 host service without changing storage, protocol, or runtime boundaries.
```

1. Create `tldw_chatbook/Utils/logs_service.py` implementing `LogRecord`, `LEVEL_FILTERS`, `LogsViewSnapshot`, `LogsCopyPayload`, `LogsAppendOutcome`, pure formatting/filtering/navigation helpers, `build_buffer_readers`, and the stateful app-free `LogsViewService` (zero Textual, zero Rich, zero `app`).
2. Wire `logs_service: LogsViewService` onto `ApplicationServices.platform` (`PlatformServices` in `tldw_chatbook/app_services.py`), add `"LogsViewService"` to `NARROWLY_BUILT` in `Tests/Architecture/test_application_services_bundle.py`, and point `tldw_chatbook/app.py` to `Utils.logs_service.MAX_LOG_RECORDS`.
3. Refactor `tldw_chatbook/UI/Logs_Window.py` to delegate all application logic to `LogsViewService`, preserving all widget IDs, bindings, debounce timing, and backward-compatible symbols/properties for existing UI tests; update `Tests/Architecture/app_lookup_census.tsv` for removed `UI` lookups.
4. Add Textual-free unit tests in `Tests/Utils/test_logs_service.py` and an import guard in `Tests/Architecture/test_layer_direction.py`.
5. Run targeted Logs UI tests, new Textual-free service tests, Architecture guards, boot census, `ruff`, and `./scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Extracted Logs application logic from `tldw_chatbook/UI/Logs_Window.py` into `tldw_chatbook/Utils/logs_service.py` (`LogRecord`, `LEVEL_FILTERS`, `LogsViewSnapshot`, `LogsAppendOutcome`, `LogsCopyPayload`, `passes_filter`, `display_message`, `compile_filter_pattern`, `format_status_line`, `format_header_health`, `error_row_indices`, `next_error_row_index`, `build_buffer_readers`, and `LogsViewService`) with zero Textual, Rich, DB, or `app` dependencies.
- Wired `logs_service: LogsViewService` onto `ApplicationServices.platform` (`PlatformServices` in `tldw_chatbook/app_services.py`) via narrow buffer readers (`build_buffer_readers`), with no app attribute alias (ADR-250) and pinned under `NARROWLY_BUILT` in `Tests/Architecture/test_application_services_bundle.py`.
- Switched `tldw_chatbook/app.py` boot import from `UI.Logs_Window.MAX_LOG_RECORDS` to `Utils.logs_service.MAX_LOG_RECORDS` (`+0/-0` lines, keeping ADR-097 `ui_ready_modules` neutral at `1039/1042`).
- Refactored `tldw_chatbook/UI/Logs_Window.py` (`831 -> 509` lines) and `tldw_chatbook/UI/Screens/logs_screen.py` to delegate to `LogsViewService`, lowering `UI` in `Tests/Architecture/app_lookup_census.tsv` from `1306` to `1301` (`-5`) and removing `_log_buffer`, `_log_records`, `_log_records_lock`, `_log_records_seq` from `Tests/Architecture/app_private_attrs.txt` (`-4`).
- Production diagnostic inventory review (`Docs/security/production-diagnostic-inventory.json`): reviewed `tldw_chatbook/UI/Screens/logs_screen.py` via `check_persistent_diagnostic_inventory.py --statements`; the single `logger.error` call kept identical count (1 -> 1) and logs only the integer `buffered` record count (`len(self.logs_window.service.records)`) and exception — no user content, secrets, paths, or URLs interpolated.
- Verification:
  - `Tests/Utils/test_logs_service.py` (7/7 passed, Textual-free)
  - `Tests/UI/test_logs_ux_fixes.py` (11/11 passed), `Tests/UI/test_logs_mount_backfill.py` (3/3 passed), `Tests/UI/test_logs_filter_persist_debounce.py::test_revert_during_in_flight_write_is_persisted_without_unmount` (passed; the other 4 tests in that file lack `@private_profile_test` and hit the same pre-existing macOS `/private/var/folders` `RecoveryRequired` failure on `dev`).
  - Architecture & boot guards (`test_layer_direction.py` including new `test_logs_service_imports_without_textual`, `test_app_string_lookup_census.py`, `test_application_services_bundle.py`, `test_module_size_ratchet.py`, `test_ui_ready_module_census.py`): all passed.
  - `ruff check --select F,E9`: clean; `./scripts/preflight.sh` (with mypy ratchet): exit 0.
<!-- SECTION:NOTES:END -->
