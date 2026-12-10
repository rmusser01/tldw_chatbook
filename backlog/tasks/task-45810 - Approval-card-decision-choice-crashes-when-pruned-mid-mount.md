---
id: TASK-45810
title: Approval card decision choice crashes when pruned mid-mount
status: In Progress
assignee: []
created_date: 2026-12-10 19:01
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
- [ ] #1 An approval card decision choice that is pruned before or during its own mount no longer raises
- [ ] #2 A deterministic test reproduces both prune shapes on the approval card's choice and fails without the fix
- [ ] #3 The approval card, MCP approval and buddy conversation UI tests pass on this branch, rebased onto dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the nightly trace: `_on_mount` -> exit-gate wrapper (app not exiting) -> `query_one(SelectOverlay)` on a childless `ApprovalChoice`, which is the "pruned before its own children mounted" shape from Tests/Widgets/test_prune_safe_select.py.
2. Add a test that drives both of that file's reconstructions against `ApprovalChoice` and confirm it fails as in CI.
3. Make `ApprovalChoice` subclass `PruneSafeSelect`. It is the only Select the card constructs, and PruneSafeSelect is already resident at UI-ready, so the module census does not move.
4. Run the prune-safe, approval card, MCP approval and buddy conversation tests.
<!-- SECTION:PLAN:END -->
