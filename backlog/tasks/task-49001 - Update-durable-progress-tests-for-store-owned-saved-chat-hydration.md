---
id: TASK-49001
title: Update durable progress tests for store-owned saved chat hydration
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 15:45'
labels:
  - tests
  - console
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two cases of `test_durable_discard_contention_keeps_mounted_reads_and_heartbeat_responsive` fail every time on `dev`. Any PR that changes this file, or a test file it imports, gets a red required check for a reason it did not cause. The cases guard quitting while a saved chat is still loading, so it must first be settled whether the tests are out of date or quitting lost that protection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each of the two cases it is shown whether the test or the app was wrong
- [x] #2 The cancelled hydration case checks that disposing the runtime waits for the physical read, and fails when that wait is removed
- [x] #3 The rollback case checks that the rollback by the restore's creator succeeds
- [x] #4 Every case in `Tests/UI/test_console_durable_progress.py` passes, with no sleep added and no limit raised
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both failures on `dev`.
2. Compare hydration, rollback, runtime disposal and database retirement with the rule in ADR-244 and `Docs/Architecture/console.md`.
3. Update the stale expectations, or fix the app where it breaks that rule.
4. Remove the wait from the app temporarily to show the hydration cases notice.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both tests were out of date; the app is right. Only `Tests/UI/test_console_durable_progress.py` changed. The rules moved in `40dc6c053a` (ADR-244).

- **`cancelled_hydration_dispose`**: the test expected a cancelled `hydrate_console_session` to stay alive until its physical read ended. A caller now only observes a task the store owns, so cancelling it ends its wait at once. Returning early is safe because `ConsoleRuntime.dispose` awaits `close_saved_session_operations` before its deadline starts, then shuts the store's executor down with `wait=True`, and app quit awaits the runtime before it retires database handles. The old assertion is replaced by three: the caller is cancelled, the store's task is still running, and the read has not finished.
- **`restore_rollback_dispose`**: the test rolled back a restore it had no right to. A restore without a `cleanup_owner` is published at once, and only the creator of an unpublished one may roll it back. The test now passes the owner, checks the result, and checks that the same call without the owner is refused. Every rollback call in the app passes its owner or operation.
- All three hydration cases now check that the read and the store's task are done when the drain returns, that the half-loaded chat is gone, and that disposal raised nothing; the saved case used to ignore an error from disposal. The sample is taken at the drain because later disposal steps wait for the same read and would hide a missing drain.

Evidence:
- The two failures were read from CI job 160023892236, whose test file and saved-chat, store and runtime sources are identical to this branch's base.
- Negative controls, run on the throwaway copy below: with the drain disabled the check reads `[(False, False)]` (cancelled and saved hydration cases), and with the call removed it reads `[]` (cancelled case). With disposal made to raise, the saved case fails.
- Local runs used a throwaway copy with longer time windows, because the Mac was too loaded (load average about 95) for the test's 1.2 s writer window. All 23 cases passed there.
- CI ran the real file with its original time limits in job 160185308083 (`758fcd7483` merged into `b1fa51f79b`): 23 passed in 199.79 s. The check for errors from disposal in the saved case was added after that run; the three hydration cases passed with it on the throwaway copy.
<!-- SECTION:NOTES:END -->
