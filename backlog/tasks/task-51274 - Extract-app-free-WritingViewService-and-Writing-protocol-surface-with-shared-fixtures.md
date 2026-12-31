---
id: task-51274
title: Extract app-free WritingViewService and Writing protocol surface with shared fixtures
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-31 17:16'
labels:
  - architecture
  - ratatui
  - writing
  - adr-385
  - adr-250
dependencies:
  - task-51273
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 1 & 2** for the **Writing (`F10`, route `writing`)** destination, stacked on `#4697` (`arch/watchlists-ratatui-view`):

1. **Step 1 — App-Free `WritingViewService` (`tldw_chatbook/Writing_Interop/writing_view_service.py`)**:
   - Owns all durable Writing view state in Python (ADR-385 Rule 1) with zero Textual or `TldwCli` imports (ADR-250).
   - Wraps `WritingScopeService` (local + optional server backends) to project projects, hierarchical outline rows (manuscripts, chapters, unassigned chapters, scenes), active scene prose (`body_markdown`, word count, status, optimistic `version`), scene version history, trash recovery entries, and Story Bible entries (`character`, `world_info`, `plot_line`, `plot_hole`).
   - Supports Quiet / Workbench mode, backend switching, filtering, selection, navigation context, full CRUD with optimistic `expected_version` enforcement, monotonic `revision` tracking, subscriber push notifications, safe error sanitization, and clean `aclose()` lifecycle teardown.
2. **Step 2 — Strict v3 `writing.*` Control Protocol, Golden Fixtures & Rust Transport Coalescing**:
   - Register `writing.snapshot.request/response`, `writing.command.request/response`, and `writing.changed` on the existing v3 `Canvas/control_protocol.py` + `shell-rs/src/protocol.rs` framing (ADR-385 Rule 4).
   - Implement mirrored Python (`tldw_chatbook/Writing_Interop/protocol.py`) and Rust (`shell-rs/src/writing_protocol.rs`) strict decoders/validators with exact field sets, `bool`-is-not-`int` checks, finite/range bounds, and UTF-8 byte caps (including 64 KiB prose body budget).
   - Add 6 shared golden fixtures under `Tests/fixtures/protocol/writing/` (5 positive + comprehensive negative cases) pinned by both Python (`Tests/Writing/test_writing_view_service_and_protocol.py`) and Rust (`shell-rs/tests/writing_protocol_fixtures.rs`).
   - Add latest-wins highest-revision `writing.changed` coalescing and RPC helpers (`request_writing_snapshot`, `send_writing_command`, `wait_writing_changed`, `drain_pending_writing_changed`) in `shell-rs/src/transport.rs` with loopback test coverage in `shell-rs/tests/transport_loopback.rs`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 1–2 for Writing (`F10`), matching the established Home (`TASK-51256`), ACP (`TASK-51260`), Plugins (`TASK-51262`), Kanban (`TASK-51264`), Schedules (`TASK-51266`), Workflows (`TASK-51268`), Calendar (`TASK-51270`), and Watchlists (`TASK-51272`) slices.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] `tldw_chatbook/Writing_Interop/writing_view_service.py` implements app-free `WritingViewService` with zero Textual/`TldwCli` imports, full local/server projection, Quiet/Workbench mode, CRUD + optimistic versioning, version/trash/Story Bible operations, sanitized error handling, monotonic revisions, subscriber notifications, and `aclose()` lifecycle guard.
- [ ] `tldw_chatbook/Canvas/control_protocol.py`, `tldw_chatbook/Writing_Interop/protocol.py`, `shell-rs/src/protocol.rs`, `shell-rs/src/writing_protocol.rs`, and `shell-rs/src/transport.rs` implement strict v3 `writing.*` RPCs and highest-revision `writing.changed` coalescing.
- [ ] `Tests/fixtures/protocol/writing/` contains 6 shared golden fixtures verified by both `Tests/Writing/test_writing_view_service_and_protocol.py` and `shell-rs/tests/writing_protocol_fixtures.rs`, plus transport loopback test coverage in `shell-rs/tests/transport_loopback.rs`.
- [ ] All targeted Python/Rust/architecture/static/inventory checks and **Gemini 4 Neon** `/requesting-code-review` pass with `Ready to merge? Yes`.
<!-- AC:END -->

## Implementation Notes

Pending implementation.
