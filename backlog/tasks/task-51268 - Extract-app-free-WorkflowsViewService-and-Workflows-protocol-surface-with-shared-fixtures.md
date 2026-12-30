---
id: task-51268
title: Extract app-free WorkflowsViewService and Workflows protocol surface with shared fixtures
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 14:20'
labels:
  - architecture
  - ratatui
  - workflows
  - adr-385
  - adr-250
dependencies:
  - task-51267
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 1 & 2** and **ADR-250** for the **Workflows (`Ctrl+8`)** destination, stacked on `#4677` (`arch/schedules-ratatui-view`):

1. **Step 1 — App-free `WorkflowsViewService` (`tldw_chatbook/Workflows/workflows_view_service.py`)**:
   - Build an app-free, Textual-free `WorkflowsViewService` over `DocumentService`, `DraftSession`, and optional `WorkflowSession` supporting Library search/selection, Step navigation & structural editing (`add_step`, `duplicate_step`, `move_step`, `delete_step`, `edit_field`), Revision history inspection & copy-to-head, Validation (`dependency_issues`, required catalog fields, `admit_definition` run readiness), Draft save/discard, Run status & review/effect/cancel controls, serialized `_mutation_lock`, monotonic `revision`, and exception-isolated `subscribe(listener)` push notifications.
2. **Step 2 — Strict v3 `workflows.*` protocol, golden fixtures, and Rust mirror**:
   - Register `workflows.snapshot.request`/`.response`, `workflows.command.request`/`.response`, and content-free `workflows.changed` in `tldw_chatbook/Canvas/control_protocol.py`.
   - Implement `tldw_chatbook/Workflows/protocol.py` (`WorkflowsProtocolHostHandler`, strict validation, char-bounded sanitization & wire capping, cross-field invariants, path-free error messages).
   - Commit 6 golden fixtures under `Tests/fixtures/protocol/workflows/` and a 1:1 Rust mirror (`shell-rs/src/workflows_protocol.rs`, `protocol.rs`, `transport.rs`, `lib.rs`) with highest-revision `workflows.changed` coalescing and cross-language fixture + loopback tests.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 1–2 and ADR-250 for the Workflows destination following the established Home, ACP, Plugins, Kanban (`TASK-51264`), and Schedules (`TASK-51266`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `tldw_chatbook/Workflows/workflows_view_service.py` provides an app-free, Textual-free `WorkflowsViewService` over `DocumentService`/`DraftSession`/`WorkflowSession` supporting Library, Steps, Revisions, and Run views, workflow/step/draft/revision/run commands, validation/readiness projection, capability gating, and monotonic revisions.
- [x] Strict v3 `workflows.*` messages (`workflows.snapshot.*`, `workflows.command.*`, `workflows.changed`) are registered in `Canvas/control_protocol.py`, implemented in `Workflows/protocol.py` with host-side capping/sanitization, and mirrored 1:1 in `shell-rs/src/workflows_protocol.rs` and `shell-rs/src/transport.rs` with 6 golden fixtures under `Tests/fixtures/protocol/workflows/`.
- [x] Python tests (`Tests/Workflows/test_workflows_view_service_and_protocol.py`), Rust fixture/loopback tests (`shell-rs/tests/workflows_protocol_fixtures.rs`, `shell-rs/tests/transport_loopback.rs`), `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

- **Step 1 (`tldw_chatbook/Workflows/workflows_view_service.py`)**: App-free, Textual-free `WorkflowsViewService` over `DocumentService`, `DraftSession`, and optional `WorkflowSession` with batched `asyncio.to_thread` SQLite reads, serialized `_mutation_lock`, monotonic revisions, `aclose()` lifecycle cleanup for owned `DraftSession`, `OpaqueNumber`-safe `projected_field_text(..., as_json=True)` step excerpts, `value_type` + `multiline` field metadata, locked-draft selection/filter consistency, and exact-effect SHA-256 digest binding (`pending_effect_digest` + `effect_digest` on `answer_effect`) over real `WorkflowSession` / `RunView` / `EffectRequest` contracts.
- **Step 2 (`tldw_chatbook/Canvas/control_protocol.py`, `tldw_chatbook/Workflows/protocol.py`, `shell-rs/src/workflows_protocol.rs`, `shell-rs/src/protocol.rs`, `shell-rs/src/transport.rs`)**: Strict v3 `workflows.snapshot.request`/`.response`, `workflows.command.request`/`.response`, and content-free `workflows.changed` with 1:1 Python↔Rust validation (strict explicit-`null` rejection, 16 KiB field value ceiling, lone-surrogate safety, cross-field snapshot invariants), 6 golden fixtures under `Tests/fixtures/protocol/workflows/` (including 27 cross-language negative fixture cases), and highest-revision `workflows.changed` coalescing on `ShellControlSession`.
- **Verification**:
  - `ruff check`: 0 issues; `mypy`: 0 issues; `scripts/check_persistent_diagnostic_inventory.py --diff`: no drift.
  - `pytest -q Tests/Workflows/test_workflows_view_service_and_protocol.py Tests/Architecture/test_layer_direction.py Tests/Architecture/test_module_size_ratchet.py`: 238 passed.
  - `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`: all 20 Rust binaries passed (including 27 invalid workflows fixtures, 10 transport loopback tests, and all 9 live Python↔Rust loopback tests).
- **Code Review**: Gemini 4 Neon `/requesting-code-review` R1 flagged 3 Critical + 9 Important + 6 Minor findings; all addressed in `e48e43efe3` and verified in **Gemini 4 Neon R2 (`Ready to merge? Yes`)**.
