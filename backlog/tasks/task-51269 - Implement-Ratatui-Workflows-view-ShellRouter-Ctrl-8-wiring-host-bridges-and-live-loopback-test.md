---
id: task-51269
title: Implement Ratatui Workflows view, ShellRouter Ctrl+8 wiring, host bridges, and live Python-Rust loopback test
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 15:00'
labels:
  - architecture
  - ratatui
  - workflows
  - adr-385
  - adr-250
dependencies:
  - task-51268
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 3 & 4** for the **Workflows (`Ctrl+8`)** destination, stacked on `#4678` (`arch/workflows-service-and-protocol`):

1. **Step 3 — Native Ratatui `WorkflowsView`** (`shell-rs/src/workflows_view.rs`):
   - Render shared top nav chrome + Workflows status header, 4 view tabs (`1` Library, `2` Steps, `3` Revisions, `4` Run), split list + detail inspector (responsive compact layout at narrow widths), validation issues list, and run/review/effect controls.
   - Support safe keyboard interactions: `j`/`k`/`Up`/`Down` selection, `Tab`/`BackTab` pane focus, `1`–`4` view tabs, `/` filter input + `c` clear filter, `n` new workflow prompt, `a` add authorable step picker (`media_ingest`, `prompt`, `llm`, `wait_for_human`, `notes`), `d` duplicate step, `K`/`J` move step up/down, `x` delete step, `e` edit selected step field (aware of `value_type` / `as_json`), `s` save revision, `u` discard draft, `v` validate draft, `Enter` inspect revision (in Revisions view) / return to draft (`b`) / copy inspected revision to head (`C`), and run controls (`X` cancel run, `y`/`N` approve/deny effect with exact `pending_effect_digest` or accept/reject review), plus `r` refresh, monotonic revision reconciliation, ANSI/OSC/C1 display sanitization, and bounded 80-col footer hints.
2. **Step 4 — Unified `ShellRouter`, `main.rs`, and Python host bridges**:
   - Add `NativeDestination::Workflows` (`Ctrl+8`), `workflows_available`, `workflows` view state, `workflows.changed` coalescing, Home deep-link (`workflow_id` / `view`) routing, and handoff-return refresh in `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` (`--demo-workflows`, `--demo-shell --start workflows`, `--live-shell --start workflows`).
   - Wire `workflows_handler` + thread-safe coalesced `publish_workflows_changed` in `tldw_chatbook/Logs/shell_host_bridge.py`, `"workflows"` route-guard support + lazy `_build_demo_workflows_service` + `--emit-workflows-after-ms` in `tldw_chatbook/Chat/console_shell_host.py`, and lazy `_resolve_app_workflows_service` + `AppConsoleShellBridge` subscription/rollback in `tldw_chatbook/Web_Server/external_shell_host.py`.
   - Add unit, router, Python bridge, and real live Python↔Rust loopback tests (`shell-rs/tests/workflows_view_and_router.rs`, `shell-rs/tests/python_rust_shell_router_loopback.rs`, `Tests/Workflows/test_workflows_shell_host_bridge.py`).

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 3–4 for the Workflows destination following the established Home, ACP, Plugins, Kanban (`TASK-51265`), and Schedules (`TASK-51267`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `shell-rs/src/workflows_view.rs` implements `WorkflowsViewState`, `WorkflowsUiIntent`, keyboard navigation, filter/create/add-step/edit-field modals, step/draft/revision/run commands (passing exact `pending_effect_digest` on `answer_effect`), revision monotonicity, ANSI/OSC/C1 sanitization, and responsive wide/compact rendering.
- [x] `shell-rs/src/shell_router.rs`, `shell-rs/src/lib.rs`, and `shell-rs/src/main.rs` integrate `NativeDestination::Workflows` (`Ctrl+8`), Home deep-linking (`workflow_id`/`view`), availability fallback to Textual handoff, `--demo-workflows`, and live `workflows.*` reconcile/command loops.
- [x] `Logs/shell_host_bridge.py`, `Chat/console_shell_host.py`, and `Web_Server/external_shell_host.py` wire `workflows.*` RPCs, thread-safe highest-revision `workflows.changed` pushes, `"workflows"` route-guard flip/rollback, and lazy app-service resolution (zero eager SQLite open).
- [x] Rust view/router tests (`shell-rs/tests/workflows_view_and_router.rs`), real Python↔Rust live loopback test (`real_python_host_and_rust_shell_router_drive_live_workflows`), Python bridge tests (`Tests/Workflows/test_workflows_shell_host_bridge.py`), Architecture tests, static gates (`ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `cargo fmt/clippy/test`), and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

- **Step 3 (`shell-rs/src/workflows_view.rs`)**: Pure Ratatui `WorkflowsView` (`Ctrl+8`) with Library, Steps, Revisions, and Run views, strict view-gating on step/run actions, client-side type validation on `as_json` field edits (`integer`/`boolean`/`object`/`array`), `Ctrl`/`Alt` modifier guards across all 6 modals, `workflow_id`-bound modal reconciliation, `list_follow_selection` `PageUp`/`PageDown` scrolling, tail-windowed inline prompt rendering, ADR-299 loading/view footer hints, revision monotonicity, ANSI/OSC/C1 display sanitization, and Split/Stacked/ListOnly responsive layout.
- **Step 4 (`shell-rs/src/shell_router.rs`, `shell-rs/src/main.rs`, `shell-rs/src/lib.rs`, `Logs/shell_host_bridge.py`, `Chat/console_shell_host.py`, `Web_Server/external_shell_host.py`)**: Integrated `NativeDestination::Workflows` (`Ctrl+8`), `workflows_available` handoff fallback, Home deep-link (`workflow_id`/`view`), `--demo-workflows`, `--demo-shell`/`--live-shell --start workflows`, thread-safe highest-revision `publish_workflows_changed`, `"workflows"` route-guard flip/rollback, lazy `_resolve_app_workflows_service` (zero eager SQLite open), and `AppConsoleShellBridge` subscription & failure cleanup.
- **Verification**:
  - `ruff check`: 0 issues; `mypy`: 0 issues; `scripts/check_persistent_diagnostic_inventory.py --diff`: no drift.
  - `pytest`: 15/15 Workflows + bridge tests passed, 231/231 Architecture tests passed (246/246).
  - `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`: all 21 Rust binaries passed (including 5/5 `workflows_view_and_router` and all 10 live Python↔Rust loopback tests including `real_python_host_and_rust_shell_router_drive_live_workflows`).
- **Code Review**: Gemini 4 Neon `/requesting-code-review` R1 flagged 2 Critical, 3 Important, and 5 Minor findings; all addressed in `e392cbb603` and signed off in **Gemini 4 Neon R2 (`Ready to merge? Yes`, 0 Critical, 0 Important)**.
