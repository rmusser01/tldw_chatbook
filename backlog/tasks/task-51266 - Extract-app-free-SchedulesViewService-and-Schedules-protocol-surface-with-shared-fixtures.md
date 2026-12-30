---
id: task-51266
title: Extract app-free SchedulesViewService and Schedules protocol surface with shared fixtures
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-30 19:51'
labels:
  - architecture
  - ratatui
  - schedules
  - adr-385
  - adr-250
dependencies:
  - task-51265
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 1 & 2** and **ADR-250** for the **Schedules (`Ctrl+7`)** destination, stacked on `#4667` (`arch/kanban-ratatui-view`):

1. **Step 1 — App-free `SchedulesViewService` & pure `Scheduling/unified_rows.py`**:
   - Move the pure, Textual-free unified queue row projection (`UI/Screens/scheduling/unified_rows.py`) into `tldw_chatbook/Scheduling/unified_rows.py` with a lossless compatibility re-export shim in `tldw_chatbook/UI/Screens/scheduling/unified_rows.py`.
   - Create an app-free, Textual-free `SchedulesViewService` (`tldw_chatbook/Scheduling/schedules_view_service.py`) over `SchedulingService` / `ScheduledTasksDB` + `scheduler_heartbeat` supporting the unified Queue (`all`/`active`/`paused`/`completed` chips + substring search + deep-link focus), Automation Results inbox (`unread`/`read`/`dismissed` review), Conflicts view, detail hydration (runs, incidents, source refs, capability gating), serialized `_mutation_lock`, monotonic `revision`, and `subscribe(listener)` change notifications.
2. **Step 2 — Strict v3 `schedules.*` protocol, golden fixtures, and Rust mirror**:
   - Register `schedules.snapshot.request`/`.response`, `schedules.command.request`/`.response`, and content-free `schedules.changed` in `tldw_chatbook/Canvas/control_protocol.py`.
   - Implement `tldw_chatbook/Scheduling/protocol.py` (`SchedulesProtocolHostHandler`, strict validation, host-side wire capping & sanitization, path-free error messages).
   - Commit 6 golden fixtures under `Tests/fixtures/protocol/schedules/` and a 1:1 Rust mirror (`shell-rs/src/schedules_protocol.rs`, `protocol.rs`, `transport.rs`, `lib.rs`) with highest-revision `schedules.changed` coalescing and cross-language fixture + loopback tests.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 1–2 and ADR-250 for the Schedules destination following the established Home, ACP, Plugins, and Kanban (`TASK-51264`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] `tldw_chatbook/Scheduling/unified_rows.py` hosts the pure unified row adapter with zero Textual/UI imports and `tldw_chatbook/UI/Screens/scheduling/unified_rows.py` re-exports all symbols compatibly without breaking existing Scheduling tests.
- [ ] `tldw_chatbook/Scheduling/schedules_view_service.py` provides an app-free, Textual-free `SchedulesViewService` supporting Queue, Results, and Conflicts views, chip/search filtering, deep-link `apply_nav_context`, reminder/definition/result/incident/sync commands, capability/transfer-lock gating, and monotonic revisions.
- [ ] Strict v3 `schedules.*` messages (`schedules.snapshot.*`, `schedules.command.*`, `schedules.changed`) are registered in `Canvas/control_protocol.py`, implemented in `Scheduling/protocol.py` with host-side capping/sanitization, and mirrored 1:1 in `shell-rs/src/schedules_protocol.rs` and `shell-rs/src/transport.rs` with 6 golden fixtures under `Tests/fixtures/protocol/schedules/`.
- [ ] Python tests (`Tests/Scheduling/test_schedules_view_service_and_protocol.py`, `Tests/Scheduling/test_unified_rows.py`), Rust fixture/loopback tests (`shell-rs/tests/schedules_protocol_fixtures.rs`, `shell-rs/tests/transport_loopback.rs`), `ruff`, `mypy_gate.py`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->
