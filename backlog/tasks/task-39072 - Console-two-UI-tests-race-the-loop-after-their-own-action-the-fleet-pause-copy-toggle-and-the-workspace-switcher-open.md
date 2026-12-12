---
id: TASK-39072
title: >-
  Console: two UI tests race the loop after their own action (the fleet
  pause-copy toggle and the workspace switcher open)
status: In Progress
assignee:
  - '@claude'
created_date: '2026-11-06 17:16'
labels:
  - console
  - tests
  - flaky
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two Console UI tests fail on dev intermittently because they act before work they started has landed. (1) Tests/UI/test_console_automatic_work_pause.py::test_pause_copy_is_painted_with_no_live_children_and_survives_view_clear calls _sync_console_agent_section, closes the fleet section with set_open(False), scrolls, then clicks the fleet toggle expecting it to open. A coalesced fleet sync (_run_coalesced_console_agent_fleet_sync -> _sync_console_agent_section -> _sync_console_fleet_surface_flags) often lands between the set_open(False) and the click and re-opens the section, so the click closes it and the notice has no region (the helper's own assertion message then raises AttributeError on the app's missing region). Instrumented 2026-11-06 on dev 2684e5453f and on TASK-36571.1's branch: the same set_open sequence on both trees, failing 3 of 4 probe runs on dev and 2 of 4 on the branch; whole-file interleaved runs failed 2-3 of 7 params in most runs on both. (2) Tests/UI/test_console_workspace_lifecycle.py's switcher tests press Alt+W and pause 0.2 s before querying the modal's Rename/Archive buttons; the switcher is pushed by a worker after two off-loop registry reads (about 50-60 ms each), and when the test runs after another in the same process the modal is often not yet mounted (is_mounted False, no buttons; the buttons appeared 650-940 ms after the press in the failing runs). Whole-file interleaved runs failed in 3 of 8 runs on each tree. Both run in the CI Tests/UI shards.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The pause-copy test waits until the fleet section's sync has settled before closing it, and fails if the click does not open the section showing the pause notice
- [x] #2 The workspace lifecycle tests wait for the switcher's rows (or its mount) instead of a fixed pause, and still fail when the Rename or Archive control is missing
- [ ] #3 Each file passes 10 of 10 whole-file runs on dev with two other pytest processes running
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Part 1 (pause-copy test): check whether 2503743e9b (TASK-39044) already met AC 1 on origin/dev: it waits for the populated fleet's one auto-open before closing, waits for the closed section's toggle, and asserts the pause notice is laid out after the click before reading the painted copy.
2. Part 2: replace `_open_switcher`'s `pause(0.2)` in `Tests/UI/test_console_workspace_lifecycle.py` with a bounded wall-clock wait (the shared `Tests/UI/pump_probe.until`) for the switcher modal on top, mounted, with its rows composed; the Rename/Archive assertions stay in each test, so a missing control still fails.
3. Evidence: a temporary mutation that delays the worker's `push_screen` makes the old helper fail and the new helper pass (mutation reverted).
4. Repeat runs: whole-file runs of the lifecycle file with two other pytest processes running; the same for the pause-copy file if its run time allows.
5. ruff gate, preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Part 1 (pause-copy test) was already fixed by 2503743e9b (TASK-39044): `test_pause_copy_is_painted_with_no_live_children_and_survives_view_clear` waits for the populated fleet's one auto-open (`_console_fleet_section_auto_opened`) before `set_open(False)`, waits for the closed section's toggle, and after the click asserts the pause notice is laid out (`notice.region.area > 0`) before checking the painted copy; its diagnostic no longer raises on the App. No change here. Checked here: one whole-file run of that file (unchanged dev code) passed all 8 params of that test; a negative control that removes the expanding click fails it with "the pause notice was never laid out after the expanding click".

Part 2: `Tests/UI/test_console_workspace_lifecycle.py`'s `_open_switcher` no longer pauses 0.2 s after Alt+W. It waits, bounded at 10 s with the shared `Tests/UI/pump_probe.until`, for a mounted `ConsoleWorkspaceSwitcherModal` on top with its rows composed, then one `pilot.pause()`; the tests still assert their Rename/Archive controls, so a missing control fails. The same file's archive confirmation raced the same way (a worker pushes `ConfirmationDialog` after an off-loop registry read) and Undo's restore raced a fixed 0.4 s pause, so for AC 3 those now also wait, bounded: `_wait_for_archive_confirmation` keeps each test's old pause and then waits for the dialog's `#confirm-button`; Undo waited for the workspace to read unarchived; since the review follow-up below it waits for its `Restored Receipt` notice. The old pauses before the confirmation stay on purpose, as pacing: answering the dialog sooner (a first version without them) raised the teardown-only `DuplicateIds` in 7 of 10 runs (below).

Evidence (Windows, base origin/dev `647f3e6484`, private-profile runner with a throwaway plugin marking items `bootstrap_profile`, because without it every test in this file fails here at `_build_test_app` with `RecoveryRequired: raw_source_selection_changed`):
- Mutation: `await asyncio.sleep(2.0)` before the switcher's `push_screen` in `UI/Console_Modules/workspace.py` (reverted): dev's helper failed 6 of the 8 switcher-opening tests at `assert isinstance(modal, ConsoleWorkspaceSwitcherModal)`; the new helper failed none at the switcher. With a 2.0 s delay before the confirmation push as well, the first version of the new waits failed none at either wait (its one failure was the `DuplicateIds` below).
- Ten whole-file runs, two parallel streams while other sessions ran 8-14 pytest python processes (CPU near 100 %): dev's file passed 0 of 10 (rechecks-draft 8 at the confirmation, receipt-undo 4 at the confirmation and 3 at Undo, archive-flow 2 at the confirmation and 2 `DuplicateIds`, no-lifecycle-buttons 1 at `_open_switcher`). This change: 9 of 10; the one failure is `DuplicateIds: 'console-active-workspace'` raised from `ConsoleWorkspaceContextTray.recompose` during `test_archive_flow_confirms_and_falls_back_to_default`.

AC 3 is not met: answering sooner left the archive's queued tray rebuilds running into teardown, where they raise a test-only `DuplicateIds` (also `console-workspace-conversations` once on dev). `run_test` stops the app without `exit()`, so `_exit` is never set; the tray's rebuilds never overlap in the running app. That is TASK-39072.1 / PR #4142 (an `is_running` guard in `ConsoleWorkspaceContextTray.recompose`), not merged yet; the pacing pause before the archive confirmation can go once #4142 lands. For the pause-copy file AC 3 was not measured over 10 runs (one run took 17.7 minutes here); that one run had 3 failures in other tests of the file (`test_run_history_and_manual_send_leave_old_paused_chain_unchanged`, `test_mount_seed_discovers_saved_results_without_badges`, `test_legacy_completion_intake_repaints_the_pause_without_recovery`), not investigated.

Files: `Tests/UI/test_console_workspace_lifecycle.py`. Checks: ruff gate (0.16.6) passed; preflight: every check but the known local Canvas Mermaid one.
- CI follow-up (2026-12-11): the PR's light-tier smoke ran this file and all 10 tests failed at setup with `RecoveryRequired: raw_source_selection_changed` (the per-test config redirect; same cause as TASK-45970). The file now carries a module `pytestmark = pytest.mark.bootstrap_profile`. Locally with `run_private.py`: 10 failed without it, 10 passed with it.
- Review follow-up (2026-12-12): the remaining fixed pauses before reading worker-finished state are bounded waits. After Confirm, archive-flow and receipt-undo wait for `WorkspaceArchiveReceiptModal` (pushed after the write, the Default fallback and the notice). Restore as... waits for the rename modal, then for the `Restored Recovered A` notice. The rename flow waits for its modal and notice: it failed once at `pause(0.3)` with the modal pushed but not yet composed. Undo waits for its `Restored Receipt` notice, and its timeout message names `archived`, the notices and the top screen. Rechecks-draft captures `notify` and waits for the draft refusal before asserting the workspace stayed unarchived. Mutation (reverted): `await asyncio.sleep(1.0)` before the `archive_workspace` call in `UI/Console_Modules/workspace.py` made a03f6c9b13's archive-flow and receipt-undo fail at their archived assertions; this version passed both. Six whole-file runs with `run_private.py` (no plugin; the module marker covers the profile), two streams, 22-24 other pytest processes: 59 of 60 test calls passed. The one failure was the switcher not opening within the 10 s bound while the loop was starved (9.5 s between log lines). No `DuplicateIds` in these runs or in the two before them. Five runs had teardown errors, all `Native app workers remain uncertain; config retirement refused` (the default executor did not join within conftest's 3 s grace). They hit five tests, three of which this change does not touch; one run was fully clean. AC 3 stays unticked.
- Review pass 2 (2026-12-12): the reviewer suspected the new waits made teardown errors likelier, because each ends the test right after the product starts a `_sync_native_console_chat_ui` worker. The shared `_wait_for_console_quiet` did not fit. With the receipt covering the Console it times out on `attach not reconciled` (attach reconciles on resume). After a resume it also waits for the resume work, which overran its fixed 15 s bound once under load (Restore as). So the file has `_wait_for_console_sync`, which waits (bounded by `_SETTLE_SECONDS`) only for `sync in progress` and that worker to clear. Equal-load A/B, two parallel streams (old,new,old and new,old,new), 3 whole-file runs per head, 14-18 other pytest processes. Round 1, with the settle in archive-flow, receipt-undo and Restore as: 34f2f238ad had 0 teardown errors and 1 call failure (archive-flow, the teardown `DuplicateIds` `console-workspace-conversations`); the settled version had 2 teardown errors, both Restore as [size0], plus 1 on [size1] in a sanity run. The wait pushed the exit of the tests that end with the Console resuming into the resume's thread work. Round 2, with the settle in archive-flow only (receipt still up, no resume): 3 of 3 runs clean on each head, 0 teardown errors on either. `_SETTLE_SECONDS` is 15 s now (was 10 s), matching `_wait_for_console_quiet`. Every wait returns on the first poll where its condition holds, and no test here asserts latency, so the bound only sets how long a broken case takes to fail. The one miss at 10 s was a starved loop, not a missing switcher.
<!-- SECTION:NOTES:END -->
