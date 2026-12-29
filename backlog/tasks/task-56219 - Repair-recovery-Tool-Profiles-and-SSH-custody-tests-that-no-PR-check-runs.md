---
id: TASK-56219
title: Repair recovery, Tool Profiles and SSH custody tests that no PR check runs
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 13:45'
labels:
  - tests
  - recovery
  - settings
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
These four tests fail on dev, two of them always and two only on a busy machine. A PR that changes the app does not run their files, so nothing reported it when PR 3345 broke the two recovery tests on 2026-12-24. A test that is already red cannot report the next real fault in the same place.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each of the four tests, evidence shows whether the test or the app was wrong
- [x] #2 Each repaired test fails before the change and passes after it
- [x] #3 The Tool Profiles tests pass while the list loader is held back
- [x] #4 Other Tool Profiles tests with the same wait are found and repaired
- [x] #5 Each of the four tests still fails when the behaviour it guards is broken
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run each test on unmodified dev. Force the two timing cases instead of waiting for a busy machine.
2. Read the app code behind each failure and decide which side is wrong.
3. Repair the wait or the stand-in, and look for other tests with the same wait.
4. Run the forced cases again, run every changed file as a whole, and plant faults to check that the tests still catch them.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test changes only. In all four cases the test was wrong, not the app.

**Which side was wrong, and why**
- **`test_actual_review_retries_interruption_after_fresh_files_before_bindings` (three cases): the test.** Its stand-in for `native_files._flush_private_tree` took only positional arguments. Since PR 3345 (on dev since 2026-12-24) the function calls itself with `_custody` for every entry of a folder, and that call goes through the stand-in. The stand-in now passes every argument on.
- **`test_mounted_restored_mcp_root_review[cancel_accepted]`: the test, same cause.** The app catches the `TypeError` and shows "Request a fresh review", so the test reported only that notice. Printing the exception in a scratch copy of dev showed `hold() got an unexpected keyword argument '_custody'`.
- **`test_export_corrects_destination_without_repeating_review` (six cases): the test.** `workers.wait_for_complete()` joins only the workers that exist when it is called. The Tool Profiles page is drawn by a chain: the pane swap starts the list loader, and the loader starts the render. The test looked for a button before the loader was done. The new `_settle_workers` helper waits until no worker is left.
- **`test_original_recovery_probe_retains_tree_after_turn_return[ssh_console0-False]`: the test.** It waited until no execution was left and then expected the workspace claim to be free. ADR-285 puts the release later: the probe's thread ends its operation, then closes the turn's storage, and only then retires the turn. Measured on dev, the gap is about 1 ms. The test now waits until the runtime holds no turn, as six other tests already do.

**Other Tool Profiles tests with the same wait** (eight files)
- Every wait for the page's workers now uses `_settle_workers` (43 calls). With the list held back 0.3 s, 23 of the 39 cases I ran on dev failed (one or two per test).
- `wait_for_complete()` has a second weakness here: it raises when a newer list request cancels a running one. A finished write and every closed dialog request a new list. The review of this change found such a wait that the first round had left.
- Five tests pressed a button and waited at once. On a busy machine the action's worker does not exist yet, so the wait can return too early. They now wait for the outcome text on the page (`_wait_for_result`).
- Two clicks could take their position before a deferred scroll had run (`OutOfBounds`). They now scroll at once, as the newer files do.
- One bind test looked for the Workspaces page after a fixed pause of 0.3 s. It now also waits for the workers that draw it.
- `finish()` in `test_mcp_lifecycle_cancellation.py` waits the same way as `_settle_workers`, but importing it would load the 12,600-line `test_mcp_workbench.py` into every one of these test processes.

**Found by the first run of the PR checks**
- `test_delayed_review_cannot_outlive_its_initiating_visit[same-export]` hung until its 180 s timeout. It presses Export twice in a row, and Textual's button ignores a press for 0.2 s after the last one. In a normal run of the old version on a busy Mac the second press was lost, with 0.25 s between the two (the button's timer was late). The expected dialog never opened, and the test hung at the same line as in CI. CI probably failed the same way: its log names the line that waits, but not the first error. `_activate` now waits until the button accepts a press.
- The clean-up then hid that error: it waited for a worker whose own dialog nobody closed. Six clean-ups in three files now only release what the test held back; Textual cancels the workers when the app closes. The one in this test first cancels the review it held back: otherwise that review opens its dialog while the app closes, and a bare `CancelledError` takes the first line of the report. `_settle_workers` also gives up after 30 s and names the workers.
- `test_queued_action_cannot_acquire_refreshed_profile` had the same weakness: a failed check left a button handler blocked, so the test hung. It now releases the handler in a `finally`. Found by the review of this repair.

**Left as it is**
- `Tests/Backup_Recovery/test_restore_plan.py`: 27 cases always fail on dev for the same reason as the first two tests. Their stand-in for `archive_reader._regular` does not accept `_custody` either. Not part of this task; the nightly run reports them.
- `Tests/Utils/test_windows_folder_pins.py::test_backup_preview_sees_a_control_record_written_while_it_reads` runs only on Windows and has the same fault: its two stand-ins do not accept the new keywords. Found by reading, not run.
- `Tests/Chat/test_console_ordinary_tree.py::test_personal_context_deadline_retains_original_preparation_worker[False]` has the same early check as the SSH test and fails on dev when the claim is released 0.5 s late. The repair is the same line. It would add seven more test files to the PR checks.
- `Tests/Chat/test_console_ssh_custody.py::test_unknown_peer_proof_keeps_original_model_worker_and_storage[virtual_cleanup_false]` failed in two of four runs on a busy Mac. It waits 8 s for the send (`until`), and the send took longer. The test runs itself in a child process, and the report shows only the end of the child's log, without the failed wait. Not part of this task.
- A PR that changes only the app starts none of the four files with these tests: `test_mcp_recovery_review.py`, `test_mcp_recovery_controls.py`, `test_tool_profile_export_recovery.py` and `test_console_ssh_custody.py`. They can go red unseen again. GitHub's Linux runners also skip all 47 cases of the SSH file, which run only on 64-bit macOS, so green PR checks say nothing about that repair.

**Checked**
- **Before, on unmodified dev:** the three recovery review cases and `cancel_accepted` fail. With the list held back 0.3 s, 8 of the 9 cases in `test_tool_profile_export_recovery.py` fail, and the ninth fails at 1 s. With the claim released 0.5 s late, the SSH case fails.
- **After:** both recovery files pass as a whole (29 and 17 cases). With the list and the redraw each held back 0.3 s, all 9 export cases and all 134 cases of the other seven Tool Profiles files passed (of `test_settings_tool_profiles.py`, the 14 tests that open the page). That was before the clean-ups changed; the next entry has the run after that. The SSH file passed as a whole before the rebase (47 cases), and its named test passes with the claim held back too, also on the rebased version. There, 46 of the 47 cases passed; the other one is the test with the 8 s wait listed above.
- **The repair after the PR checks:** the old `same-export` fails in a normal run and with the button blocked for 1.5 s, both times at the line where CI hung. With the button blocked for 1 s and the list and the redraw each 0.3 s late, all 165 cases of the nine files that use the changed helpers pass; the 12 cases of the test that changed last ran again after that change. With the second press swallowed on purpose, `same-export` fails after 5 s, and the first line of the report is the `TimeoutError` of the wait for the dialog.
- **Planted faults:** nine, one at a time in the app code of a scratch run. The repaired tests caught each one.
- `./scripts/preflight.sh` and `Tests/lint/ruff_gate.py` pass. An Opus review found 14 waits, a fixed pause and one assertion that the first version had missed; all are repaired. A second one checked the repair after the PR checks; its three findings are repaired as well. A third one checked the whole branch before the merge; its three small points are repaired too.

**Files:** `Tests/Backup_Recovery/test_mcp_recovery_review.py`, `Tests/Backup_Recovery/test_mcp_recovery_controls.py`, `Tests/Chat/test_console_ssh_custody.py`, `Tests/UI/test_settings_tool_profiles.py`, seven `Tests/UI/test_tool_profile*.py` files, `backlog/docs/lessons-testing-evidence.md`, `backlog/docs/lessons-backlog-hygiene.md`.
<!-- SECTION:NOTES:END -->
