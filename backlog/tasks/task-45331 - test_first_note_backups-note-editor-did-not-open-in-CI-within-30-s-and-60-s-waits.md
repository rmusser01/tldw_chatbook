---
id: TASK-45331
title: test_first_note_backup's note editor did not open in CI within 30 s and 60 s waits
status: Done
assignee:
  - '@claude'
created_date: '2026-12-06 20:50'
updated_date: '2026-12-07 16:40'
labels:
  - follow-up
  - flaky
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
CI run 47692304665 (job 146220933083, `-n 4`) failed `test_first_run_note_creation_can_capture_live_backup`: the child script's 30 s default `until` raised TimeoutError waiting for `#library-note-title` after "create blank note". The sibling that runs the same script passed; locally the node passes. After #4027 raised the default to 60 s, the 12-07 nightly (run 47790030458, job 146533228900) failed at the same wait after 60 s.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The blank-note press goes through `pilot.click`, which resolves the button when the click lands, not a button the test found earlier
- [x] #2 A press that starts no create, and a create that opens no editor, each fail at their own check with the notes state, instead of as a bare timeout
- [x] #3 The file passes alone and under `-n 4` beside the replacement-binding file
<!-- AC:END -->

## Implementation Plan

1. #4027: raise the child `until` default 30 -> 60 s (did not fix it; see notes).
2. Press Blank note with `pilot.click` and check that a create started before waiting for the editor.
3. Make the editor wait fail with the screen and notes state instead of a bare timeout.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
First attempt (#4027) was wrong. I read the 30 s timeout as load: the call took 56.96 s in total, no product race was visible, and the file passed locally. The 12-07 nightly failed at the same wait after 60 s: both calls reached it after about 16-27 s of setup (56.96 s and 75.86 s in total), so doubling the bound bought nothing and the editor most likely never opened. The default stays at 60 s, which keeps one stalled wait's own TimeoutError inside `_run`'s 180 s and pytest's 300 s.

Likeliest cause (not yet seen in a failure, since the child's stage records are not collected in this lane): the test focused `#library-notes-create-blank` and then pressed Enter. `LibraryNotesCanvas` calls `refresh(recompose=True)` from background work, so a recompose between the two can leave the Enter on a removed button, and nothing logs it. A second silent path exists: `_begin_library_note_create` returns without a notice while `create_running` or the notes mutation fence is set.

Fix: `pilot.click('#library-notes-create-blank')` resolves the button when the click lands. Then `until(create_counter > 0)` (the counter only rises) checks that the press started a create; if it did not, the test fails with `blank note press started no create` and `{'fenced', 'running'}`, which tells the two silent paths apart. If the create starts but no editor opens, the editor wait fails with `a started create opened no editor` and the screen type, `create_running`, `create_status` and the fence. Whether the click fixes the failure is unproven until nightlies pass; if one fails again, its message now names the stage. Negative control: with the click replaced by `pilot.pause()`, the node fails with `('blank note press started no create', {'fenced': False, 'running': False})` in 74.6 s. On dev 330dc068b3: the file alone 4 passed in 74.0 s, and under `-n 4` beside `test_first_replacement_binding.py` 29 passed in 159.7 s. The file runs only in push and nightly jobs (tier policy), so its CI evidence is the next nightly.

Lesson added to `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
