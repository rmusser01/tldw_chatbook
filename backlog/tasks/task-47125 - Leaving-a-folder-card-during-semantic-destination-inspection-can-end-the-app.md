---
id: TASK-47125
title: Leaving a folder card during semantic destination inspection can end the app
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 17:45'
labels:
  - ui
  - bug
  - textual
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-47110 (base c44b958915). In `Widgets/Settings_Widgets/project_index_binding_card.py`, Approve destination starts `_confirm_semantic` with `run_worker(..., exclusive=True)` and the default `exit_on_error=True`. The worker awaits `asyncio.to_thread(self._inspect_semantic_destination, ...)`, then on a failed or changed inspection calls `self._feedback(...)`, which queries `.project-index-feedback`. If the card is removed during that inspection (leaving the folder's Settings detail), removal drops the feedback row before Unmount cancels the worker, the lookup raises `NoMatches`, and the worker error ends the app. On a matching inspection it instead pushes the disclosure dialog for a card that is leaving. TASK-47110 guarded the card's other worker (`_launch`'s `run`) with Textual's removal state; this one was out of its scope. TASK-47112's helper-indirect scan would also list it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A real-path test removes the card while the destination inspection is pending (Tests/UI/removal_window.py) and fails before the fix
- [x] #2 After the fix the app keeps running, nothing paints, and no disclosure dialog opens once the card is leaving
<!-- AC:END -->

## Implementation Plan

1. Add a Pilot test in Tests/UI/test_workspace_project_index_settings.py, parametrized over the inspection's three outcomes (fails, destination changed, destination matches): press Approve destination, hold the inspection thread, remove the card with one row held (Tests/UI/removal_window.py), release the inspection once the feedback row has left, and assert the worker succeeds, the app keeps running and no ConfirmationDialog is pushed. Show it red on the unfixed code.
2. In `_confirm_semantic`, recheck Textual's removal state (`_pruning`/`_closing`) right after the inspection await, before any feedback lookup or the dialog push (TASK-47110's guard shape). The inspection is read-only, so nothing persisted is skipped.
3. Lane the new test by node in scripts/ui_pr_gate_census.txt and raise MINIMUM_FILES by one; run Tests/CI, ruff, preflight and the light-job selection.

## Implementation Notes

`_confirm_semantic` now rechecks Textual's removal state (`_pruning`/`_closing`) right after the inspection await and returns before any feedback lookup or the disclosure dialog push. The failed-inspection branch moved below that check (`selected = None` in the `except`), so one guard covers all three outcomes. The inspection is read-only and approval is only posted after the dialog, so nothing persisted is skipped. `_feedback`'s other callers are synchronous handlers or `_launch`'s `run`, which TASK-47110 already guards.

Test: `Tests/UI/test_workspace_project_index_settings.py::test_destination_inspection_finishing_while_the_card_leaves_paints_nothing[fails|changed|matches]` presses Approve destination on a mounted card, holds the inspection thread, removes the card with its reload button held (`Tests/UI/removal_window.py`), releases the inspection once the feedback row has left, and asserts no ConfirmationDialog, worker SUCCESS (any `_feedback` call would raise `NoMatches`, the row being gone) and `host.is_running`.
- Before the fix (c5cc090078 + test): 3 failed. fails/changed: `WorkerFailed: Worker raised exception: NoMatches("No nodes match '.project-index-feedback' on ProjectIndexBindingCard(classes='h-auto')")`; matches: `assert not isinstance(host.screen, ConfirmationDialog)` -> `ConfirmationDialog()` was on screen.
- After: 3 passed (serial, 15.2 s). Both card files whole (RUN_NO_CONFIG_PATH=1, -n 4): 43 passed.
- Laned by node in `scripts/ui_pr_gate_census.txt` (file runs 133.6 s whole); `MINIMUM_FILES` 3229 -> 3230. Tests/CI + ruff gate 2459 passed, 2 skipped; preflight all passed; light-job selection (9 targets, RUN_NO_CONFIG_PATH=1) 79 passed. The card has no ADR-097 size budget; the timer-path inventory and size ratchet pass (234 passed).

Files: `tldw_chatbook/Widgets/Settings_Widgets/project_index_binding_card.py`, `Tests/UI/test_workspace_project_index_settings.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`.
