---
id: TASK-55621
title: Repair the Console navigation tests and run them in PR checks
status: Done
assignee:
- '@claude'
created_date: 2026-12-28 10:35
updated_date: 2026-12-28 15:10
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
- [x] #1 All 16 cases pass on a branch from the current `dev`
- [x] #2 The notes say for each case whether the test or the product was wrong, and why
- [x] #3 A Console the user has left does not search its own screen when a turn starts or finishes
- [x] #4 A reply the user can see does not stay marked as unread
- [x] #5 No assertion is dropped or loosened, and each repaired test still fails when what it protects is broken
- [x] #6 PRs that change UI code or this file run the whole file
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
| `both_outer_navigation_races[before_task-ordinary]` | product | see "Product fault 1" |
| `both_outer_navigation_races[before_task-main_agent]` | product and test | the same, and the stand-in bridge |
| `terminal_row_and_receipt` | product and test | see "Product fault 2", and the stand-in bridge |
| `both_outer_navigation_races[during_stream-main_agent]`, `agent_interior_work` (4) | test | stand-in bridge |
| `async_interior_phase[async_preparation]` | test | it held `_capture_rag_context`, but a sent turn has used `_capture_frozen_rag_context` since TASK-33940.4 |
| `hidden_completion` | test | it read the previous chat's transcript, which stays mounted but hidden |
| the other 5 | test | only the general causes below |

General causes, all in the test:
- The tests lacked the `bootstrap_profile` mark, so the app refused to start.
- They sent turns past the prepared capture that the Console has required since 11d71e5db5.
- They expected leaving the Console to detach its screen, and coming back to build a new one. The route now keeps the screen (TASK-31520). The tests ask `has_answerable_view()` instead, and get a new screen through a changed runtime identity (TASK-39161).

**Product fault 1: a hidden Console searched its own screen.** When a turn starts, the archive recovery feature prepares its controls on the Console and checks that the user can answer them. It did this on a hidden Console too, which cost 9 or 10 searches of a screen nobody sees. Those controls could never count, because the check already required the screen to be the current one. `ConsoleArchiveRecoveryView` now asks the cheap questions first and searches only on the current screen. One edge: if the turn starts on a hidden Console that never showed these controls, and the user comes back before the turn is admitted (evidence search, provider check and tool connection come first, so this can take seconds), this one turn does not get the recovery tool. It gets no wrong permission.

**Product fault 2: a reply on screen stayed unread.** A finished turn gets an "unread" mark, and painting the reply clears it. The Console can paint the reply shortly before the database writes the mark. The runtime notices this and asks the visible Console for another paint. But the text had not changed, so the Console skipped that paint, and nothing cleared the mark. The chat stayed unread while the user looked at the reply. After the repair of the bridge the case failed in 13 of 30 repeats, each time because the mark stayed. `request_transcript_sync` now forces the paint. The runtime is its only caller, and it calls only when it finds such a mark.

The review found a second order with the same result: any paint threw away a read of the marks that was under way, also when that paint had nothing to clear, and nobody read again. `acknowledge_rendered_terminal_receipts` now returns first when every receipt was acknowledged before. When a paint shows a receipt for the first time, it still voids the read, and then asks for a new one.

**Product fault 3: a Console the user had left still redrew itself on late requests.** A background read of the character context asks for a control bar refresh 0.2 seconds later. If the user left in between, the hidden Console ran it, with 35 to 42 searches. The hidden Console now skips it, because every return refreshes everything. In the same way, a late request for a paint no longer starts the refresh timer of a hidden Console, and a paint that ends after the user left no longer marks a reply as read that nobody saw.

**The stand-in bridge.** The tests replaced the Console's agent bridge with a small object. Since 11d71e5db5 the bridge also prepares each turn's sources, and only the real class is accepted. With the stand-in no agent turn finished, the next send was refused, and the app waited for the turn at exit. That was the hang, and it hid the first error. The tests now use the real bridge and replace only `run_reply`.

**Also changed in the test**
- The time limits of 3 to 10 seconds are one hang guard of 60 seconds. No test asserts a speed. With slow running forced on a busy Mac, single steps took 22 to 53 seconds, and every one was reached.
- After coming back, the tests wait until the reply is painted and marked as read before they check it. Both happen on background workers.
- A test turn now starts the Console's refresh timer, as a real send does. Without it, the check that a hidden Console stops refreshing could not fail.
- The tests that count work on a hidden Console count transcript refreshes from the moment the user left, as before. Screen searches and shell updates now count only once the Console has gone quiet. A paint that was running when the user left ends on the hidden screen, and that costs up to 35 searches, once. The next screen's navigation bar also publishes the unread state once. The turn is held at a fixed point during this wait, so nothing it does is missed. A Console that never goes quiet fails the test. A failure names who searched the screen.
- After the turn ends, these tests wait for quiet again before they check the counts. A refresh that the end of a turn asks for comes 0.2 seconds later.
- `_admit_turn` waits until the turn before it has retired. The test admits turns directly, without the prompt queue, so a second one shortly after a painted reply is refused. A user's Enter is queued there.
- A turn that ends before the point a test waits for now fails with the turn's result, not with a bare timeout.
- `return_during_live_turn` also checks that the text appears while the turn still runs. The second fix would otherwise hide a returned Console that no longer refreshes.

**Evidence** (2026-12-28, on dev 097186b3c3)
- The whole file passes in one run (21 cases: the 16 old ones and 5 new), and twice more in repeats (42 of 42). Before the counting rule for searches was final, 1 of 10, 1 of 16 and 4 of 12 repeats failed. With it, none has.
- With slow running forced on a busy Mac, cases can still fail, because Textual gives an app 30 seconds to start and that limit is not ours.
- No assertion is dropped. Six checks for `runtime.view is None` now ask `has_answerable_view()`, because the route keeps the screen. One check reads only the transcripts on display. Searches and shell updates count from a later moment, as described above. Three assertions in existing tests are new.
- Four tests are new: a mark written after its reply was painted (two orders), a paint during a read of the marks, a paint that ends after the user left, and late requests to a hidden Console. Each fails without the fix it covers.
- Eight throw-away copies of the final version, each with one thing broken. Each made the tests fail that protect it: the old search order (9 searches), leaving cancels the turn, no repaint after coming back, an old screen may detach its successor, no refresh for a returned Console, a background approval is not announced, a hidden Console goes on refreshing (507 searches), a late control bar refresh runs on a hidden Console (20 searches).
- Related tests pass: turn attention, receipt acknowledgements, poll reconciliation, terminal attention, hook review (130), runtime ownership (100), and the archive recovery cards, dispatch and follow-up files (145).
- `test_console_archive_recovery_flow.py`: 42 of 43 passed. In `test_restore_as_requires_fresh_final_name_confirmation` the click on Save in the rename window missed once on a busy machine. It is not this change: with slow running forced, the test fails 3 of 6 times with the old product file and 1 of 6 with the new one.
- One failure is not explained. During the review, `return_during_live_turn` once timed out at normal speed (1 of 26) before the first text arrived. It has not come back since, and the test now says why a turn ends early.

**PR checks.** `scripts/ui_pr_gate_census.txt` names the whole file instead of one test. That leaves the number of entries as it was.

**Still failing on `dev`, not part of this task:**
- 4 of 6 tests in `test_console_store_continuity.py`, 3 in `test_console_headless_wake_fires.py` and 3 in `test_console_agent_fleet_sync_coalescing.py`, for the missing `bootstrap_profile` mark. No PR check runs them.
- `test_screen_push_runs_a_bounded_number_of_control_bar_syncs` counts 10 to 12 refreshes where 8 are allowed, with and without this change.
- `test_console_visible_turn_attention.py[start_chatting]` fails whenever `test_console_poll_reconciliation.py` runs before it in the same process, with and without this change (2 of 2 each). Alone it passes (16 of 16 each).
<!-- SECTION:NOTES:END -->
