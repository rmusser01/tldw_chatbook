---
id: TASK-47905
title: Undo must not delete a pre-existing ignored file an agent wrote
status: To Do
created_date: 2026-12-19 22:23
labels:
- console
- change-review
- data-loss
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 independent review of the folder-mode design (Docs/superpowers/specs/2026-12-19-console-folder-mode-design.md §4.4). Change review force-adds the paths a turn's write tools touched only at the end snapshot (Workspaces/change_turn_tracker.py:29, WRITE_TOOL_NAMES at :55). A file the folder's .gitignore ignores and that existed before the turn (.env is the canonical case) is therefore missing from the baseline. After an agent writes it, the turn diff shows it as Added, and Undo All's un-create path (Workspaces/change_revert.py) would delete the user's original file instead of restoring its earlier content. The module's own docstring gives the same reasoning for keeping read tools out of the force-add set. Reproduce with a failing test first: a pre-existing ignored file, a write_file to it in a turn, then Undo All. If it reproduces, fix it so Undo restores the pre-turn content or refuses with a clear reason, and never deletes a file that existed before the turn.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A regression test writes a pre-existing gitignored file during a turn, runs Undo All, and proves the original content survives (it fails on the current code if the bug is real)
- [ ] #2 Undo All never deletes a file that existed before the turn; it restores the pre-turn content or refuses that path with a plain reason
- [ ] #3 If the bug does not reproduce, Implementation Notes record the evidence and the task closes without code changes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
