---
id: TASK-45810
title: Approval card decision choice crashes when pruned mid-mount
status: Done
assignee: []
created_date: 2026-12-10 19:01
updated_date: '2026-12-10 19:20'
labels:
- console
- approvals
- nightly
- bug
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 12-10 nightly (run 48514724422, dev 498a527f00) failed `Tests/UI/test_buddy_conversation_modal.py::test_buddy_clock_claim_keeps_render_and_owner_boundaries[finishing]` with `NoMatches: No nodes match 'SelectOverlay' on ApprovalChoice(...)`, raised from `Select._on_mount`. The approval card's `set_batch` rebuilds every decision row on a new round, phase or presentation revision. Two rebuilds in quick succession can therefore prune a row's `ApprovalChoice` before it has finished mounting; the test's `finishing` case flips the phase twice without a pause. `ApprovalChoice` was a stock `Select`, which still raises in that state; the guard for it, `PruneSafeSelect` (TASK-1960), was never applied to this widget. In the app, the same race is an app-level crash whenever the card rebuilds twice before its rows mount.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An approval card decision choice that is pruned before or during its own mount no longer raises
- [x] #2 A deterministic test reproduces both prune shapes on the approval card's choice and fails without the fix
- [x] #3 The approval card, MCP approval and buddy conversation UI tests pass on this branch, rebased onto dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the nightly trace: `_on_mount` -> exit-gate wrapper (app not exiting) -> `query_one(SelectOverlay)` on a childless `ApprovalChoice`, which is the "pruned before its own children mounted" shape from Tests/Widgets/test_prune_safe_select.py.
2. Add a test that drives both of that file's reconstructions against `ApprovalChoice` and confirm it fails as in CI.
3. Make `ApprovalChoice` subclass `PruneSafeSelect`. It is the only Select the card constructs, and PruneSafeSelect is already resident at UI-ready, so the module census does not move.
4. Run the prune-safe, approval card, MCP approval and buddy conversation tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ApprovalChoice` now subclasses `PruneSafeSelect`. A row choice the card prunes before or during its own mount no longer reaches into children it never got.

- Cause: `set_batch` rebuilds every row with `remove_children(".approval-row")`. A second rebuild before the first rows finish mounting prunes a registered but uncomposed choice. Its Compose mounts nothing, Mount still dispatches, and stock `Select._setup_options_renderables` raises `NoMatches` for `SelectOverlay`. The exit gate (`install_select_exit_gate`) does not apply, because the app is not exiting.
- `ApprovalChoice` is the only Select the card constructs (`set_batch` and `_update_mounted_single_row`). `PruneSafeSelect` is already resident at UI-ready, so the module census does not move.
- `Tests/Widgets/test_prune_safe_select.py` runs both existing DOM reconstructions against `ApprovalChoice`.
  - It checks that nothing raises and that the value still advances.
  - Without the fix, both cases fail, one of them with the nightly's exact message.
  - The file now runs in the fast PR lane (`derived-artifacts.yml`), so a revert fails a PR, not only the nightly.
- Verified on dev 2fc70869d4:
  - Prune-safe file: 16 passed.
  - Fast-lane contract tests (`Tests/CI/test_derived_artifacts_workflow.py`, `test_tiered_ci.py` and three more): 462 passed.
  - 25 approval, buddy, MCP approval, Select-rule and census files: 586 passed and 6 failed.
    - `test_reason_draft_survives_sync_and_is_cleared_for_a_new_round` failed only under load. Rerun on its own, it passes on both this branch and dev.
    - The other five fail the same way on dev itself: the UI-ready module census, `test_approval_decision_select_keeps_its_bounded_share_of_the_row`, both `test_denial_paths_deliver_each_rows_reason` cases, and `test_first_open_paints_an_answerable_card_nav_away_path`. They predate this change.
  - `test_chat_approval_card.py`, `test_console_mcp_approval.py` and `test_buddy_conversation_modal.py` pass in full.
  - preflight and `Tests/lint/ruff_gate.py` pass.
- Local review: no Critical or Important code findings. The Minors are fixed: the import order, the wording, the value assert and the lane.
<!-- SECTION:NOTES:END -->
