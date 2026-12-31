---
id: task-51272
title: Extract app-free WatchlistsViewService and Watchlists protocol surface with shared fixtures
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-30 22:07'
labels:
  - architecture
  - ratatui
  - watchlists
  - adr-385
  - adr-250
dependencies:
  - task-51271
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 1 & 2** for the **Watchlists (`Ctrl+5`, route `watchlists_collections`)** destination, stacked on `#4689` (`arch/calendar-ratatui-view`):

1. **Step 1 — App-free `WatchlistsViewService` (`tldw_chatbook/Subscriptions/watchlists_view_service.py`)**:
   - Coordinates `WatchlistScopeService` + optional `WatchlistBundleService` + optional `ClientNotificationsDB` across all 7 Watchlists sections (`items`, `sources`, `runs`, `rules`, `notifications`, `artifacts`, `overview`) and both backends (`local`, `server`) with zero Textual, `UI`, or `TldwCli` imports.
   - Supports bounded typed snapshots, Reader scopes (`all`, `today`, `starred`, `unassigned`, `watchlist`, `source`), item status/search filters, item status updates (`new`/`reviewed`/`ingested`/`ignored`), star toggle, mark-all-read + undo (`restore_items_new`), source CRUD & `check_now`, watchlist bundle CRUD & source membership, run observation & cancellation, alert rule CRUD/toggle, notification read/dismiss, briefings/artifacts inspection, overview KPIs, sanitized error messages, `aclose()` lifecycle enforcement, and content-free `WatchlistsChangeNotification` subscriptions.
2. **Step 2 — Strict v3 `watchlists.*` control protocol + shared golden fixtures + 1:1 Rust mirror & transport**:
   - Register `watchlists.snapshot.request/response`, `watchlists.command.request/response`, and `watchlists.changed` in `tldw_chatbook/Canvas/control_protocol.py` + `CanvasControlClient.send_watchlists_changed_event`.
   - Implement strict Python protocol models & `WatchlistsProtocolHostHandler` in `tldw_chatbook/Subscriptions/protocol.py` with exact-key validation, integer/string/array bounds, C0/DEL/C1 control-character sanitization, and 6 committed golden fixtures under `Tests/fixtures/protocol/watchlists/` (including negative cases).
   - Mirror 1:1 in Rust (`shell-rs/src/watchlists_protocol.rs`, `protocol.rs`, `lib.rs`, `transport.rs`) with highest-revision `watchlists.changed` coalescing and transport loopback + fixture tests.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 1–2 for the Watchlists destination following the established Home, ACP, Plugins, Kanban (`TASK-51264`), Schedules (`TASK-51266`), Workflows (`TASK-51268`), and Calendar (`TASK-51270`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] `tldw_chatbook/Subscriptions/watchlists_view_service.py` provides an app-free `WatchlistsViewService` with zero Textual/UI/app imports covering all 7 Watchlists sections, local/server backends, scopes/filters, item/source/watchlist/run/rule/notification/briefing actions, `aclose()` enforcement, sanitized errors, and content-free change subscriptions.
- [ ] `tldw_chatbook/Subscriptions/protocol.py` and `tldw_chatbook/Canvas/control_protocol.py` implement strict v3 `watchlists.*` models, `WatchlistsProtocolHostHandler`, and `send_watchlists_changed_event`.
- [ ] Shared golden fixtures under `Tests/fixtures/protocol/watchlists/` (including negative cases) round-trip and enforce error-code parity across Python and Rust.
- [ ] `shell-rs/src/watchlists_protocol.rs`, `protocol.rs`, `lib.rs`, and `transport.rs` mirror the Python contract 1:1 with highest-revision `watchlists.changed` coalescing.
- [ ] Python service/protocol/fixture tests, Rust fixture & transport loopback tests, `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

Pending implementation.
