---
id: task-51274
title: Extract app-free WritingViewService and Writing protocol surface with shared fixtures
status: Done
assignee:
  - '@agent'
created_date: '2026-12-31 17:16'
updated_date: '2026-12-31 17:42'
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
   - Add latest-wins highest-revision `writing.changed` coalescing and RPC helpers (`request_writing_snapshot`, `send_writing_command`, `wait_writing_changed`, `take_writing_changed`) in `shell-rs/src/transport.rs` with loopback test coverage in `shell-rs/tests/transport_loopback.rs`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 1–2 for Writing (`F10`), matching the established Home (`TASK-51256`), ACP (`TASK-51260`), Plugins (`TASK-51262`), Kanban (`TASK-51264`), Schedules (`TASK-51266`), Workflows (`TASK-51268`), Calendar (`TASK-51270`), and Watchlists (`TASK-51272`) slices.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `tldw_chatbook/Writing_Interop/writing_view_service.py` implements app-free `WritingViewService` with zero Textual/`TldwCli` imports, full local/server projection, Quiet/Workbench mode, CRUD + optimistic versioning, version/trash/Story Bible operations, sanitized error handling, monotonic revisions, subscriber notifications, and `aclose()` lifecycle guard.
- [x] `tldw_chatbook/Canvas/control_protocol.py`, `tldw_chatbook/Writing_Interop/protocol.py`, `shell-rs/src/protocol.rs`, `shell-rs/src/writing_protocol.rs`, and `shell-rs/src/transport.rs` implement strict v3 `writing.*` RPCs and highest-revision `writing.changed` coalescing.
- [x] `Tests/fixtures/protocol/writing/` contains 6 shared golden fixtures verified by both `Tests/Writing/test_writing_view_service_and_protocol.py` and `shell-rs/tests/writing_protocol_fixtures.rs`, plus transport loopback test coverage in `shell-rs/tests/transport_loopback.rs`.
- [x] All targeted Python/Rust/architecture/static/inventory checks and **Gemini 4 Neon** `/requesting-code-review` pass with `Ready to merge? Yes`.
<!-- AC:END -->

## Implementation Notes

Implemented ADR-385 Rule 5 Steps 1 & 2 for Writing (`F10`, route `writing`) on `arch/writing-service-and-protocol` (stacked on `#4697` `arch/watchlists-ratatui-view`):

- **App-Free Host Service (`tldw_chatbook/Writing_Interop/writing_view_service.py`)**:
  - Zero Textual/`TldwCli` imports (ADR-250 / ADR-385 Rule 1).
  - Wraps `WritingScopeService` (local + optional server) to project projects, hierarchical outline rows (`manuscript`, `chapter`, `scene`, `unassigned_chapters`), active scene prose (`body_markdown`, optimistic `version`, word count), scene version history (with `v["payload"]` fallback for local word count), trash recovery entries, Story Bible entries (`character`, `world_info`, `plot_line`, `plot_hole`), overview counters, and keyword-verified `WritingScopeService.get_capability(...)` flags.
  - Supports Quiet/Workbench mode, backend switching, filtering with lockstep outline/scene reconciliation, full CRUD + optimistic `expected_version` validation, strict `trash_id` parsing, UTF-8-safe `_truncate_utf8` (reserving 3 bytes for `"…"`), C0/DEL/C1 control-char stripping, SQLite/token/path error sanitization without benign-English false positives, monotonic `revision` (including `force_refresh=True`), push subscribers, and idempotent `aclose()`.
- **Strict v3 `writing.*` Control Protocol & Transport**:
  - Registered `writing.snapshot.request/response`, `writing.command.request/response`, and `writing.changed` in `tldw_chatbook/Canvas/control_protocol.py` (with `send_writing_changed_event`) and `shell-rs/src/protocol.rs`.
  - Mirrored 1:1 strict validators in `tldw_chatbook/Writing_Interop/protocol.py` and `shell-rs/src/writing_protocol.rs` (exact field sets, recursive explicit-`null` rejection, control-char rejection, `bool`-is-not-`int`, UTF-8 byte caps up to 64 KiB prose body, action invariants, encode-time validation).
  - Added latest-wins highest-revision `writing.changed` coalescing and RPC helpers (`take_writing_changed`, `wait_writing_changed`, `request_writing_snapshot`, `send_writing_command`) in `shell-rs/src/transport.rs`.
- **Golden Fixtures & Tests**:
  - 6 shared fixtures under `Tests/fixtures/protocol/writing/` (5 positive + 27 negative cases) pinned by `Tests/Writing/test_writing_view_service_and_protocol.py` and `shell-rs/tests/writing_protocol_fixtures.rs`, plus `broker_roundtrips_writing_snapshot_command_and_coalesces_writing_changed_highest_revision` in `shell-rs/tests/transport_loopback.rs`.
- **Verification & Review**:
  - `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`: **26/26** Rust test binaries passed (incl. `4/4` `writing_protocol_fixtures` and `13/13` `transport_loopback`).
  - `pytest` Writing (`5/5`) + Architecture + SQLite raw connection census (`232/232` passed).
  - `ruff check` + `mypy`: **0 issues**; `scripts/check_persistent_diagnostic_inventory.py --diff`: **no drift**.
  - **Gemini 4 Neon** `/requesting-code-review`: Round 1 (2 Critical, 7 Important, 6 Minor + test gaps) all fixed in `8dacc47b8b`; Round 2 **Ready to merge? Yes** (0 Critical, 0 Important, 0 Minor).
