---
id: TASK-46112
title: 'Library surface-swap test: the canvas-pump Export open logs two refusals on dev'
status: To Do
assignee: []
created_date: '2026-12-10 23:30'
labels:
  - library
  - tests
dependencies: []
references:
  - Tests/UI/test_library_surface_swap_refused_on_real_screen.py
  - tldw_chatbook/UI/Library_Modules/library_browse_route_swap.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
test_library_surface_swap_refused_on_real_screen.py::test_the_export_open_awaited_on_the_canvas_pump_lands_by_fallback fails on dev with `assert 2 == 1` at `assert len(refusals) == 1` (~122). It failed both alone and in a whole-file run (3 passed, 1 failed). The log carries two "Surface swap refused" lines where the test expects one:
- "LibraryScreen adaptive reader shell leave" (library_browse_route_swap.py ~388), which comes first.
- The expected "LibraryScreen.recompose" refusal.

The test stops there, so it no longer shows whether TASK-34000.4's whole-screen fallback still lands Export. The census deliberately keeps this file out of the UI PR lane (scripts/ui_pr_gate_census.txt comment ~468-471), so no lane reports the red. TASK-44962's burn-down run saw it on dev 2fc70869d4 (.worktrees/.b3-fu/d1/lib-unrelated-dev.log). It was split out of TASK-46109 because the profile read is not its cause. It exists on dev today; the burn-down does not fix it. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The notes say whether the adaptive-reader-shell-leave refusal is a product regression on the Export open path or test drift, with the evidence
- [ ] #2 The test passes alone and in a whole-file run on dev, and still fails when the open-surface seam's recompose refusal is removed (named mutation)
<!-- AC:END -->
