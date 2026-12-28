---
id: TASK-55621
title: Repair the Console navigation tests and run them in PR checks
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-28 10:35
updated_date: 2026-12-28 10:35
labels:
- test-debt
- console
priority: medium
dependencies:
- TASK-52147
references:
- Tests/UI/test_console_turn_navigation_continuity.py
- tldw_chatbook/UI/Console_Modules/archive_recovery.py
- scripts/ui_pr_gate_census.txt
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_turn_navigation_continuity.py` checks that a chat turn the user has sent goes on when they leave the Console, and that the Console shows its result when they come back. TASK-52147 repaired one of its 16 cases. The other 15 still fail on `dev`, and no PR check runs them, so nobody would notice if leaving the Console broke a running turn. For each case, find out whether the test or the product is wrong, repair that side, and let PR checks run the file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All 16 cases pass on a branch from the current `dev`
- [ ] #2 The notes say for each case whether the test or the product was wrong, and why
- [ ] #3 A Console the user has left does not search its own screen when a turn starts or finishes
- [ ] #4 No assertion is dropped or loosened, and each repaired test still fails when what it protects is broken
- [ ] #5 PRs that change UI code or this file run all 16 cases
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run each case alone on unchanged `dev`, and log the first error before the app shuts down.
2. Start with the 9 searches on a hidden Console and find who makes them.
3. Trace each remaining cause in the product and the test, and repair the wrong side with the smallest change.
4. In throw-away copies, break what each test protects and check that it fails.
5. Name the whole file in the list that PR checks run.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**What was wrong**

| Case | Wrong side | Why |
| --- | --- | --- |
| `both_outer_navigation_races[before_task-ordinary]` | product | see "The product fault" |
| `both_outer_navigation_races[before_task-main_agent]` | product and test | the same, and the stand-in bridge |
| `both_outer_navigation_races[during_stream-main_agent]`, `agent_interior_work` (4), `terminal_row_and_receipt` | test | stand-in bridge |
| `async_interior_phase[async_preparation]` | test | it held `_capture_rag_context`, but a sent turn has used `_capture_frozen_rag_context` since TASK-33940.4 |
| `hidden_completion` | test | it read the previous chat's transcript, which stays mounted but hidden |
| the other 5 | test | only the general causes below |

General causes, all in the test:
- The tests lacked the `bootstrap_profile` mark, so the app refused to start.
- They sent turns past the prepared capture that the Console has required since 11d71e5db5.
- They expected leaving the Console to detach its screen, and coming back to build a new one. The route now keeps the screen (TASK-31520). The tests ask `has_answerable_view()` instead, and get a new screen through a changed runtime identity (TASK-39161).

**The product fault.** When a turn starts, the archive recovery feature prepares its controls on the Console and checks that the user can answer them. It did this on a hidden Console too, which cost 9 or 10 searches of a screen nobody sees. Those controls could never count, because the check already required the screen to be the current one. `ConsoleArchiveRecoveryView` now asks the cheap questions first and searches only on the current screen. One edge: if the turn starts while the Console is hidden and the user comes back within that same moment, this one turn does not get the recovery tool. It gets no wrong permission.

**The stand-in bridge.** The tests replaced the Console's agent bridge with a small object. Since 11d71e5db5 the bridge also prepares each turn's sources, and only the real class is accepted. With the stand-in no agent turn finished, the next send was refused, and the app waited for the turn at exit. That was the hang, and it hid the first error. The tests now use the real bridge and replace only `run_reply`.

**Also changed in the test**
- The time limits of 3 to 10 seconds are one hang guard of 30 seconds. No test asserts a speed.
- After coming back, the tests wait until the reply is painted and marked as read before they check it. Both happen on background workers.
- A test turn now starts the Console's refresh timer, as a real send does. Without it, the check that a hidden Console stops refreshing could not fail.

**Evidence** (2026-12-28, on dev fa318394fb)
- All 16 cases pass, in two full runs.
- Nine tests before and after. Every assertion is kept, two are new.
- Seven throw-away copies, each with one thing broken. Every one made the tests fail that protect it: the old search order, leaving cancels the turn, no repaint after coming back, an old screen may detach its successor, no refresh for a returned Console, a background approval is not announced, a hidden Console goes on refreshing.
- `test_console_archive_recovery_cards.py`, `test_console_archive_recovery_dispatch.py`, `test_console_archive_recovery_followup.py` and `test_console_runtime_ownership.py` pass.
- `test_console_archive_recovery_flow.py`: 42 of 43 passed. In `test_restore_as_requires_fresh_final_name_confirmation` the click on Save in the rename window missed once on a busy machine. That test passes 8 of 8 times with the old and with the new product file.

**PR checks.** `scripts/ui_pr_gate_census.txt` names the whole file instead of one test. The number of entries stays 3490.

**Still failing on `dev`, not part of this task:** 4 of 6 tests in `test_console_store_continuity.py` and 3 in `test_console_headless_wake_fires.py`, both for the missing `bootstrap_profile` mark. No PR check runs them.
<!-- SECTION:NOTES:END -->
