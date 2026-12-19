---
id: TASK-47814
title: Fix five UI test flakes on dev and rebalance the serial UI lane shards
status: Done
created_date: 2026-12-19 10:03
updated_date: 2026-12-19 10:03
assignee:
- '@claude'
labels:
- tests
- flake
- ci
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Five Tests/UI tests fail at random on dev and redden unrelated pull requests: the Console System Prompt chip after a prompt application, the Library note autosave across a rail switch, the Notes bulk keyword on the open note, the Personas Buddy entry ("assert '1' == None", five PRs in a day), and the Inspector outer hint at scroll end. Separately, serial UI Fast Lane jobs keep reaching their 45-minute timeout (job 2 on PR #4287 with every test passed), because the shards' stored places no longer match how long the tests now take. The owner chose to rebalance only: no new shards and no timeout change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each flaky test waits on the event its assertion depends on, and is shown to fail before the fix and pass after it under a forced or loaded ordering
- [x] #2 The serial UI lane's stored shard places are recomputed against current CI job times and the current census, with the same shard count and timeout, and the projected worst shard is lower
- [x] #3 The lane's deal and Tests/CI accept the new durations file (deal charges, recorded worst pin, every entry dealt once)
- [x] #4 Every changed test file passes whole at -n 4, the light-tier selection passes CI-style, and Tests/CI passes
- [x] #5 No product code changes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Rebase bd/devfix-combined onto origin/dev 6a6c0e2c0a (backup branches first); check each fix against dev's current test and product code and recent CI failures.
2. Drop the 12-18 shard exchange set and recompute the rebalance from the green serial UI job logs of the last day, keeping every shard's deal charge so unplaced entries stay put.
3. Check the Buddy [True-False] failure against the branch's fix; look for the [False-False] second flake under load.
4. Add the Inspector outer-hint fix (review r7) as its own commit.
5. Verify: changed files at -n 4, light tier CI-style, Tests/CI, ruff F, ruff_gate, census, markup and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Rebased the eight 12-18 commits (old base 5de0c86294, head 8f7964b3aa; backup branch bd/devfix-combined-backup-20261219) onto dev 6a6c0e2c0a with no conflicts. Dev changed none of the fixed tests (only other tests in test_console_prompts_controller.py) and none of the product paths they exercise. Dropped e5337c8b32 (the 12-18 shard exchange set): superseded by the recomputed rebalance.

Flake fixes, test-only:
- System Prompt chip (b39a89060c, a7e2d76e3a, d5087e77a8, 5a0166916f). On the rebased tree dev's test failed 1 of 8 copies at load ~65 and 8 of 8 with the readiness config read slowed 0.6 s; the branch wait passed 8 of 8 both ways. In whole-file runs at -n 4 that wait still failed in 4 of 5 runs: the publication's Console sync can hand its render to a pending request or to the timer-driven whole-sync replay (captured: no readiness worker left, `_console_sync_requested` True, chip 'set' 85-127 ms later), so d5087e77a8 counts console-sync workers and those flags. Review r2 then showed that the trailing pause let a whole Console sync, following mount-time workers outside the counted groups, paint 'set' when the apply skipped its surface re-sync (mutation M1b passed 83 of 160 runs; d5087e77a8's 'M1b 10 of 10 red' did not hold). 5a0166916f drops that pause, also counts the coalesced control-bar timer, and names the busy state on a timeout. After: M1b red 50 of 50 (10 quiet serial, 20 quiet -n 4, 20 loaded -n 4; 7f21c39f6f's test, which still had the trailing pause, passed 14 of the 20 loaded), the 1.0 s late-timer mutation red 10 of 10, unmutated green 50 of 50, a forced pending replay green 8 of 8, the slowed read green 8 of 8.
- Library note autosave (fdbe982526). CI red on #4159 (run 50376200969, dev 9408f19d0d). No local repro today: dev and branch copies both passed 36 of 36 at load 80-112; the 12-18 repro (3 of 12 on dev) stands.
- Notes bulk keyword click (c1fdba4b39, cac4c2abaa). CI red on #4118 (run 50191282766). Dev and branch copies both passed 16 of 16 at load ~70; the 12-18 forced proof stands.
- Buddy entry (a11515f100, e86abce483). It failed five times in the 110 runs since 12-18 06:00Z (50250749903, 50255460328, 50376194347, 50451123416, 50458468436), always "assert '1' == None" at dev's line 362, the assertion the fix covers. With the first-row auto-select delayed by uniform 0-1.0/1.5 s at CPU load 80-120, dev's [True-False] failed 25 of 36 (the CI message 3 times; "Buddy or destination changed" or a missing result otherwise); the branch passed 108 of 108 across all three params. Without the forced delay no [True-False] failure reproduced locally (about 240 branch runs per param at load 50-115).
- Buddy [False-False] second flake: not reproduced. About 240 branch runs at load 50-115 passed; the dialog, prepare, create and open waits took at most 0.71 s of their 2 s budgets at load ~110. Two [True-True] runs at load >= 90 failed in app teardown (CancelledError in Textual's prune) after the test body returned; never seen in CI; left as is.
- Inspector outer hint (39d2e72fe2, review r7: 2 of 708 on dev under load). Both waits now require `not rail._outer_reconcile_scheduled`, as the file's other outer-hint reads do. Forced frame (hide the hint, run `_reconcile_outer_fold()`, leaving the row shown, copy blank, pass pending): the old waits fail 5 of 5 with "assert '' == '▼ more sections — scroll'", the new pass 5 of 5. The file passes whole CI-style: 40 passed.

Shard rebalance (e1d2c427d1): 529 green serial jobs from 34 PR runs (2026-12-18 12:00Z to 2026-12-19 08:10Z), parsed with ui_lane_shard_replay.log_seconds, each job scaled by its runner speed (p95 1.20, max 1.37), dealt with the lane's own serial_deal. The model matches: each shard's median job time is its projected pytest minutes plus 2.4 min. 23 exchanges move 60 entries: 9 swap one entry for one, and 14 swap one slow entry for two whose recorded charges add up to exactly the same. Every shard's deal charge is unchanged, the 224 unplaced entries land where they did, and the recorded worst stays 30.06 min. Projected worst shard 36.8 min (job 10) to 32.9 (job 8); the swaps were also fitted to keep each half of the runs at or under 33.0, so these figures are in-sample and the real gain may be smaller. The dropped 12-18 set would leave 33.9. A runner at 1.37x still reaches about 47.5 min, so more shards or fewer test-minutes remain the only full cure.

Verification is in the PR body (.worktrees/_burndown/devfix-combined-body.md).

Changed: Tests/UI/test_console_prompts_controller.py, Tests/UI/test_library_note_autosave_recovers.py, Tests/UI/test_library_notes_select_mode_counts_and_bulk_extended.py, Tests/UI/test_buddy_character_review.py, Tests/UI/test_console_inspector_navigation.py, scripts/ui_lane_durations.json.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Five UI test flakes now wait on the events their assertions need, each proven red before and green after under a forced or loaded ordering. The serial UI lane's shard places are recomputed against a day of CI job times: projected worst shard 36.8 to 32.9 minutes, same 17 shards and 45-minute timeout. Test and data changes only.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
