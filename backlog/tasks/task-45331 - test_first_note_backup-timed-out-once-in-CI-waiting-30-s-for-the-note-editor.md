---
id: TASK-45331
title: test_first_note_backup timed out once in CI waiting 30 s for the note editor
status: Done
assignee:
  - '@claude'
created_date: '2026-12-06 20:50'
updated_date: '2026-12-07 06:25'
labels:
  - follow-up
  - flaky
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
CI run 47692304665 (job 146220933083, `-n 4`) failed `test_first_run_note_creation_can_capture_live_backup`: the child script's 30 s default `until` raised TimeoutError waiting for `#library-note-title` after "create blank note". The sibling that runs the same script passed; locally the node passes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The child script's wait default allows a loaded CI runner (60 s)
- [x] #2 The file passes alone and under `-n 4` beside the replacement-binding file
<!-- AC:END -->

## Implementation Plan

1. Raise the child `until` default 30 -> 60 s; the child stays bounded by `_run(timeout=180)`.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cause: a loaded runner (`-n 4`, the call took 56.96 s in total) can exceed a 30 s wait for the Library note editor to mount; no product race was found (no artifact survived). Fix: the one default, 30 -> 60 s, with a comment naming the run. Not 90 s: two default waits at 90 s (one slow, one stalled) can reach `_run`'s 180 s, and the parent's TimeoutExpired then hides which wait stalled; the parent bound cannot rise much because pytest's own timeout is 300 s. At 60 s one stalled wait fails with its own TimeoutError well inside both. Every other `until` either passes its own bound (90, 60, 60, 60, 100 s) or is also a UI mount wait, so none should stay short. The diff is one line and merges cleanly with #4020 (`.focus()` lines) per `git merge-tree`.

Re-run after rebasing onto dev 27776ffd51 (which has #4020's body-focus fix): with the 60 s default the file alone 4 passed in 103.3 s, and under `-n 4` beside `test_first_replacement_binding.py` 29 passed in 251.2 s, at load 28-35.
<!-- SECTION:NOTES:END -->
