---
id: TASK-48411
title: Lay out turn file card rows by file name with per-file actions
status: Done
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

- [x] #1 Each row shows the file name first, then its folder dimmed; an added file's name is green and a deleted file's name is red
- [x] #2 Counts line up at the right edge, green for added and red for removed lines; a zero count is hidden and any status other than modified shows its letter
- [x] #3 When the row is too narrow the folder shortens before the name, the counts stay visible, and the tooltip keeps the full path
- [x] #4 The open button on a row shows that exact file and change window in Change Review
- [x] #5 The more button on a row offers copying the path and undoing that file's changes, by mouse or keyboard
- [x] #6 Undoing one file uses the same confirmation, warnings and refusals as Undo All, changes no other file, and marks only that row as undone
- [x] #7 Undo All skips files that are already undone
- [x] #8 Undoing a file never deletes another file, including when a file and a folder swapped places during the turn
- [x] #9 Expanding a diff, notes, expand all, Undo All and Review keep working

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

## Implementation Notes

Each file row is now one line: name, dimmed folder, counts at the right edge, then
an open button and a more button. The more button mounts a small actions line under
the row (Copy path, Undo this file) instead of a floating menu.

- **One undo path.** A file undo is the whole-turn undo with a path and change-window
  filter, so confirmation, warnings, refusals and native ownership are the same code.
  The planner now skips files already recorded as undone.
- **Undo engine.** `git checkout <baseline> -- <path>` clears whatever blocks the path.
  When a file and a folder swapped places, that deleted files the confirmation never
  named, including untracked ones. `change_revert.py` now refuses such a restore, and
  undoes added files first, then renames, then the rest, so Undo All still reverses the
  swap. `ShadowRepo.file_bytes` reads blobs only, because `git show` also succeeds for
  a folder. An undo also refuses to remove a file through a folder that is now a link,
  and a rename's new file is moved aside until git has restored the old one, so a git
  failure cannot leave neither. All of this also covers the Review screen.
- **Diagnostics.** Three fixed-text warnings added and one removed; none includes a
  path or user content. Inventory regenerated after reading them.
- **Enter in the transcript.** `ConsoleTranscript.on_key` stops Enter before a Button's
  own binding runs, so no card button, old or new, answered Enter there. The card now
  presses its focused button itself.
- **Cost.** All rows mount in one call. CPU time to load a 60-file card went from about
  10.7 s to 3.4 s, measured the same way on both versions on a loaded machine.
- **Tests.** The card tests' row wait is now a 10 s deadline. The old 60 polls (about
  1.2 s) had to cover 0.5 to 0.8 s of real git reads on a loaded machine.

Verified on a branch from dev 3be33fae3c, 2026-12-23: the card was rendered in the
real Console screen under the test harness with real git changes, and the open button
showed the chosen file in Change Review. It was not driven in a live terminal session.

Review fixes after rebasing onto dev 45427609ce, 2026-12-24: the row tooltip escapes
the path, so `app/[id]/page.tsx` shows whole. Undo All goes round again for a rename
that another rename was blocking. A rename refused over a linked folder no longer
brings the old file back first. The shadow repo passes file names to git literally, so
`:x` can be restored and the diff of `a*b.txt` no longer includes `acb.txt`. The
per-file undo button is disabled while an undo runs, and messages shared by both undos
say "Undo" instead of "Undo All".
