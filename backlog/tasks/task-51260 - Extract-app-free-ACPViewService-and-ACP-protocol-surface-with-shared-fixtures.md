---
id: task-51260
title: Extract app-free ACPViewService and ACP protocol surface with shared fixtures
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-29 23:36'
labels:
  - architecture
  - ratatui
  - acp
  - adr-385
dependencies:
  - task-51257
priority: high
---

## Description

Implement ADR-385 Rule 5 Steps 1 and 2 for the **ACP (`Ctrl+0`)** destination, stacked on `#4646` (`arch/home-ratatui-view`):

1. **Step 1 — App-free, Textual-free `ACPViewService`** (`tldw_chatbook/ACP_Interop/acp_view_service.py`):
   - Extract ACP runtime/session snapshot resolution, status copy, and lifecycle/handoff commands (`launch`, `restart`, `stop`, `follow_in_console`, `refresh`) out of `UI/Screens/acp_screen.py` into a thread-safe, app-free domain service driven strictly by injected callbacks.
   - Delegate `UI/Screens/acp_screen.py` (`ACPScreen`) to `ACPViewService` while preserving all widget IDs, escaped markup, tooltips, and existing UI tests.
2. **Step 2 — Strict v3 `acp.*` protocol surface & shared Python/Rust golden fixtures**:
   - Register `acp.snapshot.request/response`, `acp.command.request/response`, and `acp.changed` on `Canvas/control_protocol.py` v3 framing (zero second framing, ADR-385 Rule 4).
   - Implement `tldw_chatbook/ACP_Interop/protocol.py` (`ACPProtocolHandler`, strict schema/bounds/control-char validators, deterministic fixture exporter) and matching 1:1 Rust decoders/validators in `shell-rs/src/acp_protocol.rs` + `shell-rs/tests/acp_protocol_fixtures.rs` against `Tests/fixtures/protocol/acp/*.json`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 1–2 for the ACP destination following the established Logs (`TASK-48349`/`TASK-48350`) and Home (`TASK-51255`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] `tldw_chatbook/ACP_Interop/acp_view_service.py` and `tldw_chatbook/ACP_Interop/protocol.py` import cleanly with zero `textual`, `tldw_chatbook.UI.*`, or `tldw_chatbook.Widgets.*` imports and hold no reference to `app`.
- [ ] `tldw_chatbook/UI/Screens/acp_screen.py` delegates snapshot resolution and runtime/handoff commands to `ACPViewService` with full behavioral parity and all existing ACP UI tests passing.
- [ ] `tldw_chatbook/Canvas/control_protocol.py` and `shell-rs/src/protocol.rs` register `acp.snapshot.{request,response}`, `acp.command.{request,response}`, and `acp.changed` on v3 framing.
- [ ] `shell-rs/src/acp_protocol.rs` and `shell-rs/tests/acp_protocol_fixtures.rs` enforce 1:1 validation parity against deterministic golden fixtures in `Tests/fixtures/protocol/acp/*.json`.
- [ ] Python tests (`Tests/ACP/test_acp_view_service_and_protocol.py`, `Tests/UI/test_destination_shells.py`, `Tests/Architecture/test_layer_direction.py`), Rust (`cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`), `ruff`, diagnostic inventory diff, `./scripts/preflight.sh`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->
