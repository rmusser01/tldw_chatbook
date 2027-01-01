---
id: TASK-45867
title: >-
  The stale-Media-deadline test read the Prompts entry's own filter landing as
  the deadline's disarm
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11T01:47:00Z'
updated_date: '2027-01-01T18:40:00Z'
labels:
  - library
  - focus
  - tests
  - flaky
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_media_return_settlement.py::test_old_media_deadline_cannot_cancel_new_prompts_list_focus_arm` pins that a stale Media exact-return deadline cannot end a newer destination's list-entry focus arm (here Prompts). Found while closing TASK-45086: on Windows it failed on dev `ad87944714` 4 of 4, on `6a4765b199` and `dd2ef076d9` (before and at PR 4003's merge) 3 of 4, and on Linux CI once ("UI Fast Lane (2)", run 48231456872, attempt 2, at `250c988980`). After the stale callback and one pause the Prompts arm was gone: pending False, anchor, timer and deadline None, generation one higher.

That shape fits two causes, and they call for opposite fixes: the stale Media timer really disarms Prompts (a product bug), or the test's own wait lets the Prompts entry land and end its own arm (a test bug). This task finds which, fixes that cause, and shows the fix with a forced order and interleaved rounds.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A forced-order reproduction names the call that ends the Prompts arm in the failing shape: the stale Media deadline or the Prompts entry's own landing
- [x] #2 The test checks the stale Media deadline at a moment the newer destination's own entry cannot act; it fails under the forced order before the change and passes after
- [x] #3 The changed test still fails when the Media deadline's generation fence is removed
- [x] #4 Interleaved before/after rounds of the node, with the CPU load recorded, show the failure rate on unchanged and changed tests
- [x] #5 No timeout is lengthened, no retry is added and no test node is skipped
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Probe the failing run: log every arm, every disarm with a short stack, every focus event and both expiries (the Media deadline and the screen's own).
2. Force each order: hold the fake Prompts browse so no prompt row can mount, with and without the stale callback; run the stale deadline before the Prompts entry can act.
3. Fix whichever side the probe names; keep a mutant (generation fence removed) that the fixed test must fail.
4. Alternate unchanged and changed tests in rounds, quiet and under busy-loop load, recording CPU.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause: the test's own wait, not the product.** The test's `old_media_timer._callback()` is Textual's `partial(call_next, deadline)`, so it only queued the deadline, and the `pilot.pause()` after it also ran the Prompts arm's first entry attempt (`call_after_refresh`, queued by `_arm_library_list_entry_focus`, the last step of `_select_library_rail_row`). When no prompt row has mounted yet, that attempt takes the empty-list fallback `#library-prompts-filter` (TASK-32301 AC #4: Prompts has no wait for loading rows), and `on_descendant_focus` ends the arm for a landing that is not a row: pending False, generation +1. Whether the rows beat the first refresh is a race on the browse worker.

Evidence (Windows, dev `ad87944714`, private-profile runner):
- Probe on a failing whole-file run: `_expire_library_media_return_settlement(1, 3)` ran with the generation at 5 and returned at its fence; the next disarm was `on_descendant_focus` with focus on `Input#library-prompts-filter`.
- Forced order A, the fake Prompts browse held until the test ends: the unchanged test failed 3 of 3 at line 1268 with the reported tuple (`(False, None, ..., 6, ...) == (True, None, ..., 5, ...)`). A scratch variant that never fires the Media callback failed the same way. The changed test passed 3 of 3.
- Mutant (generation fence removed from `_expire_library_media_return_settlement`): the changed test failed 4 of 4 (2 held, 2 not), and the disarm's stack was the deadline called from the test.
- The removed tail had a second hazard: it waited for the rows and recomposed the screen inside the arm's fixed 2 s window. Under load the unchanged test failed at line 1291 (`pending is True`), because the Prompts arm's own `_expire_library_list_entry_focus` closed it first. A probed passing run saw that expiry 2.19 s after the arm, 15 ms before the test ended.

**Change (test only).** The stale deadline's body now runs synchronously right after the Prompts arm, and the state is compared with no await in between, so the destination's own entry cannot run first. A helper, `_timer_deadline_body`, unwraps `call_next` (the same unwrap as `test_library_notes_reader.py`). The test also pins that the old timer is `_expire_library_media_return_settlement` bound to the old generation. The tail is gone: it checked where Prompts' entry lands (TASK-32301's subject, racy on a cold list) and depended on the 2 s window. No timeout, retry or skip.

**Rounds** (alternating unchanged and changed, 4 processes x 4 repeats per variant, machine-wide CPU sampled every 2 s):

| set | CPU median (max) | unchanged failed | changed failed |
|---|---|---|---|
| quiet, 3 rounds | 25-31 % (33-51 %) | 37 of 48 (36 at line 1268, 1 at 1285) | 0 of 48 |
| 12 busy loops, 3 rounds | 42-43 % (88-98 %) | 14 of 48 (1 at 1268, 13 at 1291) | 0 of 48 |

Whole file on the changed tree, compared with unchanged dev: the only difference is this node passing. The other 31 failures are the local `RecoveryRequired: raw_source_selection_changed` profile trap on both trees. `ruff check` on the file and `Tests/lint/ruff_gate.py` (ruff 0.16.6) pass. Linux evidence comes from the PR's CI only.

Lesson: one rule in `backlog/docs/lessons-testing-evidence.md` and the full entry at the top of `backlog/docs/lessons-archive/lessons-testing-evidence-archive.md` (ADR-421 split the lessons files after this was written).

Files: `Tests/UI/test_library_media_return_settlement.py`, `backlog/docs/lessons-testing-evidence.md`.

**Where the test change landed.** Commit `629bd8ba8c` ("Repair the annotation and Library fixtures that block required CI", 2026-12-12) carried this test change into `dev` byte for byte, through PR #4071; the test's docstring there names this task. On 2027-01-01 PR #4075 was rebased onto `dev` `9e7e276319` and cut down to this task file and the lesson. Merging its old head onto that `dev` left the test file identical to `dev`'s, so no test was rerun for the cut-down PR; the rounds above are the evidence.
<!-- SECTION:NOTES:END -->
