---
id: TASK-48411
title: Lay out turn file card rows by file name with per-file actions
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-22'
labels:
  - console
  - change-review
  - ux
dependencies: []
priority: medium
---

## Description

After a reply that edits files, the transcript's turn file card lists each file by
its full path, so the name is hard to pick out and the counts do not line up. The
owner asked for the layout in a reference screenshot: name first, folder dimmed,
counts aligned on the right, and actions for each file.

## Acceptance Criteria

- [ ] #1 Each row shows the file name first, then its folder dimmed; an added file's name is green and a deleted file's name is red
- [ ] #2 Counts line up at the right edge, green for added and red for removed lines; a zero count is hidden and any status other than modified shows its letter
- [ ] #3 When the row is too narrow the folder shortens before the name, the counts stay visible, and the tooltip keeps the full path
- [ ] #4 The open button on a row shows that exact file and change window in Change Review
- [ ] #5 The more button on a row offers copying the path and undoing that file's changes, by mouse or keyboard
- [ ] #6 Undoing one file uses the same confirmation, warnings and refusals as Undo All, changes no other file, and marks only that row as undone
- [ ] #7 Undo All skips files that are already undone
- [ ] #8 Undoing a file never deletes another file, including when a file and a folder swapped places during the turn
- [ ] #9 Expanding a diff, notes, expand all, Undo All and Review keep working

## Implementation Plan

ADR required: no. The rows reuse the existing Change Review opener and the existing
whole-turn undo path with a file filter; no new store, owner or boundary.

1. Failing tests in Tests/UI/test_console_turn_file_card.py (layout, open, more, one-file state) and Tests/UI/test_console_turn_undo_all.py (planner filter, already-undone skip, real files).
2. Workspaces/change_revert.py: `reverted_paths(row) -> set[str]`, shared by the card and the planner.
3. review_selection.py: `prepare_console_turn_undo(provider, run_id, path=None, snapshot_id=None)`.
4. console_turn_file_card.py: Rich Text row label, the two row buttons, an inline actions line, and optional `path`/`snapshot_id` on ReviewRequested and UndoAllRequested.
5. chat_screen.py: pass those two fields through, within its size limit.
6. change_revert.py and change_tracking.py: refuse a restore that would clear a folder with files or a file standing where a folder was; undo created files first.
7. User Guide, rebuilt CSS, live check, preflight, review.
