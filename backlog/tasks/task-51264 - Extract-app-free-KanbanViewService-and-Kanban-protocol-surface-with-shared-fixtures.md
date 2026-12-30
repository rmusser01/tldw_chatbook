---
id: task-51264
title: Extract app-free KanbanViewService and Kanban protocol surface with shared fixtures
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 18:18'
labels:
  - architecture
  - ratatui
  - kanban
  - adr-385
  - adr-250
dependencies:
  - task-51263
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 1 & 2** for the **Kanban (`F9`)** destination, stacked on `#4664` (`arch/plugins-ratatui-view`):

1. **Step 1 — App-free, Textual-free `KanbanViewService` (`tldw_chatbook/Kanban_Interop/kanban_view_service.py`)**:
   - Move pure Kanban filter and refresh-stable selection logic (`FilterState`, `SelectionState`, `filter_snapshot`, `select_after_refresh`, `next_column_selection`, `moved_row_selection`, `replace_card_in_snapshot`, `find_card_by_id`) into `tldw_chatbook/Kanban_Interop/board_models.py`, keeping `tldw_chatbook/UI/Kanban/board_models.py` and `KanbanBoardScreen` delegating to it cleanly (`presentation -> domain`, zero breaking changes).
   - Extract `KanbanViewService` over `KanbanBoardCatalog` (and optional injectable loaders): owns active board resolution (with lazy local DB skip and `last_board_key` persistence), deep-link navigation context (`board_key`/`column`/`card_id`), filtering, refresh-stable selection, lazy card detail loading, Backlog.md `expected_fingerprint` conflict handling, capability-gated card/checklist/board mutations serialized by an `asyncio.Lock`, monotonic `revision`, and subscriber notification.
2. **Step 2 — Strict v3 `kanban.*` wire protocol + golden fixtures + 1:1 Rust mirror**:
   - Register `kanban.snapshot.request/response`, `kanban.command.request/response`, and coalescable `kanban.changed` in `tldw_chatbook/Canvas/control_protocol.py`.
   - Implement strict typed decoders/validators, `KanbanProtocolHostHandler`, and golden fixture export in `tldw_chatbook/Kanban_Interop/protocol.py` + `Tests/fixtures/protocol/kanban/*.json`.
   - Implement 1:1 Rust mirror in `shell-rs/src/kanban_protocol.rs` and wire `take_kanban_changed`, `wait_kanban_changed`, `request_kanban_snapshot`, and `send_kanban_command` into `shell-rs/src/protocol.rs`, `shell-rs/src/transport.rs`, and `shell-rs/src/lib.rs`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 1–2 and ADR-250 for the Kanban destination following the established Logs, Home (`TASK-51255`), ACP (`TASK-51260`), and Plugins (`TASK-51262`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] Pure filter and selection helpers live in `tldw_chatbook/Kanban_Interop/board_models.py` with full re-export compatibility in `tldw_chatbook/UI/Kanban/board_models.py` and `KanbanBoardScreen` delegation; `Tests/Kanban/test_kanban_board.py` and `Tests/Architecture/test_layer_direction.py` stay green.
- [x] `tldw_chatbook/Kanban_Interop/kanban_view_service.py` drives Kanban board discovery, switching, deep-linking, filtering, selection, lazy detail loading, and capability-gated card/checklist mutations with zero Textual and zero `app` imports.
- [x] `tldw_chatbook/Kanban_Interop/protocol.py` and `tldw_chatbook/Canvas/control_protocol.py` implement strict v3 `kanban.snapshot.*`, `kanban.command.*`, and coalescable `kanban.changed` envelopes with exported golden fixtures under `Tests/fixtures/protocol/kanban/`.
- [x] `shell-rs/src/kanban_protocol.rs`, `shell-rs/src/protocol.rs`, and `shell-rs/src/transport.rs` mirror the Python contract 1:1, decode and round-trip all golden fixtures, enforce identical bounds/error codes, and pass broker loopback coalescing tests.
- [x] Targeted Python tests, Rust `fmt/clippy/test`, `ruff`, `Tests/lint/mypy_gate.py`, diagnostic inventory diff, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

- Moved pure Kanban filter and refresh-stable selection helpers (`FilterState`, `SelectionState`, `filter_snapshot`, `select_after_refresh`, `next_column_selection`, `moved_row_selection`, `replace_card_in_snapshot`, `find_card_by_id`) into `tldw_chatbook/Kanban_Interop/board_models.py` with full re-export compatibility in `tldw_chatbook/UI/Kanban/board_models.py` and delegation in `KanbanBoardScreen`.
- Implemented app-free, Textual-free `KanbanViewService` (`tldw_chatbook/Kanban_Interop/kanban_view_service.py`) with serialized `_mutation_lock`, unified `_ensure_loaded_locked`, observed Backlog.md `(board_key, card_id) -> fingerprint` optimistic concurrency, missing-board-safe `apply_nav_context` / `select_board`, lazy card detail hydration, capability gating, and path-free wire error messages.
- Implemented strict v3 `kanban.*` protocol (`tldw_chatbook/Canvas/control_protocol.py` + `tldw_chatbook/Kanban_Interop/protocol.py`) with host-side collection capping (`MAX_KANBAN_COUNT = 1_000_000` decoupled from wire slice caps), control-char sanitization (including multiline C0/DEL/C1 filtering), cross-field snapshot invariants, synchronous golden fixture generation (`Tests/fixtures/protocol/kanban/*.json`), and 1:1 Rust mirror (`shell-rs/src/kanban_protocol.rs`, `protocol.rs`, `transport.rs`).
- Verified: `ruff check`, `Tests/lint/mypy_gate.py` (`MYPY RATCHET OK`), `scripts/check_persistent_diagnostic_inventory.py --diff` (no drift), 9/9 `Tests/Kanban/test_kanban_view_service_and_protocol.py` (including real `BacklogMdBoardAdapter` external disk-edit conflict and 8,308-task projection cap), 46/46 `Tests/Kanban/test_kanban_board.py`, 2/2 `Tests/Architecture/test_layer_direction.py`, 223/223 `Tests/Architecture/test_module_size_ratchet.py`, Rust `cargo fmt --check` / `cargo clippy --all-targets --locked -- -D warnings` / `cargo test --locked` (16 binaries / 71 tests including `kanban_protocol_fixtures` and `transport_loopback`), and **Gemini 4 Neon** R1 → R2 review (`Ready to merge? Yes`).
