---
id: task-51268
title: Extract app-free WorkflowsViewService and Workflows protocol surface with shared fixtures
status: In Progress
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
- [ ] `tldw_chatbook/Workflows/workflows_view_service.py` provides an app-free, Textual-free `WorkflowsViewService` over `DocumentService`/`DraftSession`/`WorkflowSession` supporting Library, Steps, Revisions, and Run views, workflow/step/draft/revision/run commands, validation/readiness projection, capability gating, and monotonic revisions.
- [ ] Strict v3 `workflows.*` messages (`workflows.snapshot.*`, `workflows.command.*`, `workflows.changed`) are registered in `Canvas/control_protocol.py`, implemented in `Workflows/protocol.py` with host-side capping/sanitization, and mirrored 1:1 in `shell-rs/src/workflows_protocol.rs` and `shell-rs/src/transport.rs` with 6 golden fixtures under `Tests/fixtures/protocol/workflows/`.
- [ ] Python tests (`Tests/Workflows/test_workflows_view_service_and_protocol.py`), Rust fixture/loopback tests (`shell-rs/tests/workflows_protocol_fixtures.rs`, `shell-rs/tests/transport_loopback.rs`), `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->
