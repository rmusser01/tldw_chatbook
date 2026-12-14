---
id: TASK-45711
title: Surface verification receipts and fresh-verifier pass in Console workflows
status: Done
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - console
  - agents
  - verification
  - ui
dependencies: []
references:
  - Docs/Architecture/agent-runtime.md
  - Docs/Architecture/console.md
  - backlog/decisions/356-native-phase-orchestration-runtime-ownership.md
  - backlog/docs/design-language.md
  - backlog/docs/component-patterns.md
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Under ADR-356, native phase workflows already refuse to settle tasks on model prose alone and record structured `WorkflowChildReceipt` and approved verification-wrapper artifacts. Similarly, multi-model code review already implements blinded independent verification (`code_review_verification.py`). However, users reviewing a workflow phase or completed run cannot inspect those concrete proof receipts inline at decision time, nor trigger a fresh, independent verification pass directly from the workflow completion surface.

Make "done means proven" a first-class Console UX by surfacing structured verification receipts on workflow approval and completion views and offering an explicit fresh-verifier check reusing the existing blinded verification machinery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Workflow phase approval and completion surfaces in Console display structured verification receipts (approved check command/wrapper, exit status, digest, and bounded output/diff summary) using existing `$ds-*` design tokens and component patterns, clearly distinguishing verified checks from unverified model claims.
- [x] #2 Users can launch an explicit independent fresh-verifier pass against a completed or review-ready workflow phase using the existing blinded verification architecture without widening task permissions or mutating workspace files.
- [x] #3 Missing, failed, or incomplete verification receipts are surfaced honestly with clear status indicators and never presented as passed verification.
- [x] #4 Keyboard navigation, screen-level tests, and real-app visual verification confirm the receipt display and fresh-verifier handoff work without regressing Console layout or idle storage budgets.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- **Design spec:** `Docs/superpowers/specs/2026-12-14-workflow-verification-receipts-design.md`
- **Implementation plan:** `Docs/superpowers/plans/2026-12-14-workflow-verification-receipts.md`
- **ADR decision:** `ADR required: no` (`ADR path: N/A`) — direct UI and read-only projection implementation of existing `ADR-356` (native phase orchestration & verification wrapper receipts) and `ADR-281` (blinded independent verification in `code_review_verification.py`).
- **Deliverables:**
  - `tldw_chatbook/Agents/workflow_verification_receipts.py` — pure UI-free fail-closed receipt projection (`summarize_workflow_verification`, `loading_verification_summary`, `unavailable_verification_summary`, `format_verification_summary_text`) using real `WorkflowRuntimeTask` / `WorkflowTaskAttempt` task resolution with a fail-closed multi-task guard (`plan_required_checks`), plus strictly read-only blinded handoff builder (`build_fresh_verifier_handoff`, `access="ro"`, `READ_ONLY_VERIFIER_TOOLS`, opaque 32-char `verification_unit_id`s via `code_review_verification.build_verification_units`).
  - `tldw_chatbook/Widgets/Console/console_workflow_status.py` — inline `#workflow-receipts` (`ds-panel`) displaying semantic receipt status (`.workflow-receipt-{verified,warning,error,info}`), command/wrapper, exit code, short digests, bounded stdout/stderr, change-window summary, honest async loading/unavailable recovery on Refresh, real `view.tasks` / `view.phase_id` threading, phase-isolated fresh-verifier handoff, and `#workflow-fresh-verify` action button.
  - `tldw_chatbook/UI/Console_Modules/workflows.py` — `ConsoleWorkflowsController.open_fresh_verifier` wiring with matching-chat, `access="ro"`, and `READ_ONLY_VERIFIER_TOOLS` guards, clean modal dismissal, non-destructive composer staging (`replace=False`), deferred composer focus, and read-only notification without editing `chat_screen.py`.
  - `tldw_chatbook/css/features/_console_panels.tcss` & rebuilt `tldw_chatbook/css/tldw_cli_modular.tcss` — `$ds-*` token-only receipt styles.
  - `Tests/Agents/test_workflow_verification_receipts.py` (35 unit tests) and `Tests/UI/test_console_workflow_verification_receipts.py` (30 mounted Textual & real `TldwCli`/`ChatScreen` integration tests across `120×36` and `80×24` viewports using the real compiled `tldw_cli_modular.tcss` bundle, covering verified/unverified/aliased/failed/incomplete/stale/missing/unavailable+refresh, async loading transition, multi-result switching, multi-task `runtime_tasks`, 2-phase `phase_id` isolation, duck-typed `allowed_tools` refusal, keyboard `Tab`+`Enter` traversal, real `TldwCli` dark+light theme SVG visual verification & non-destructive `ConsoleComposerBar` staging, `80×24` geometry & non-overlap, and backwards compatibility).
- **Verification:**
  - `Tests/Agents/test_workflow_verification_receipts.py`: 35 passed
  - `Tests/UI/test_console_workflow_verification_receipts.py`: 30 passed (including `@private_profile_test` real `TldwCli`/`ChatScreen` dark+light theme SVG and keyboard handoff integration)
  - `Tests/UI/test_console_sync_tick_storage.py`: 2 passed (Console idle storage check)
  - `Tests/Performance/test_boot_css_byte_budget.py`: 1 passed (boot parsed CSS byte budget)
  - `Tests/UI/test_design_token_governance.py`: 8 passed
  - `Tests/UI/test_css_bundle_sync_guard.py`: 5 passed
  - `Tests/UI/test_component_pattern_governance.py`: 19 passed
  - `Tests/Performance/test_app_import_weight.py -k module_count`: 1 passed (687/688 modules)
  - `Tests/Architecture/test_layer_direction.py`: OK (4 static checks passed)
  - `Tests/Architecture/test_module_size_ratchet.py`: 207 passed
  - `Tests/Architecture/test_screen_size_ratchet.py`: 24 passed
  - `Tests/lint/suppression_gate.py`: OK (3615 suppressions <= 3619 baseline)
  - `scripts/check_ui_pr_gate_census.py`: OK (2147 entries, floor 2147)
  - `scripts/check_backlog_task_files.py`: OK (6704 task files readable)
  - `ruff check` on all changed/added Python files: All checks passed
<!-- SECTION:NOTES:END -->
