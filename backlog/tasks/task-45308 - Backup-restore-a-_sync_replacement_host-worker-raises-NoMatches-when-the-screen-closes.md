---
id: TASK-45308
title: 'Backup restore: a _sync_replacement_host worker raises NoMatches when the screen closes'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-06 08:30'
updated_date: '2026-12-06 09:00'
labels:
  - follow-up
  - backup-recovery
dependencies: []
priority: medium
references:
  - tldw_chatbook/UI/Screens/backup_restore_screen.py
  - Tests/Backup_Recovery/test_later_rollback_credential_ui.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 32 (ci stream, TASK-43760 fix round 1, 2026-12-06). The f9 later-rollback node `Tests/Backup_Recovery/test_later_rollback_credential_ui.py::test_f9_later_rollback_requires_explicit_credential_review` failed at load 85-107 (extra busy loops on top of other sessions) and again at load about 30 (1 of 2 runs, review lens B), with the job's flags (`-n 4 --timeout=300`). The later child reached `later_body_complete`, then Textual raised `WorkerFailed: Worker raised exception: NoMatches("No nodes match '#backup-root-0' on BackupRestoreScreen()")` as `app.run_test()` closed, so `later_app_closed` never printed and the child exited 1. The traceback ends in `BackupRestoreScreen._sync_replacement_host` (`tldw_chatbook/UI/Screens/backup_restore_screen.py`, the `self.query_one(f"#backup-root-{index}", Input)` line). The next run of the same node at load 62-75 passed (head 1266e4f22c). The test's own waits did not time out; the failure is not a wait.

`_sync_replacement_host` queries a fixed set of widgets (`#backup-later-restart-note`, `#backup-root-{index}`, and others) with no mounted check. It is called from `_restore_requirements_ready` (which checks `is_mounted`), from the summary handler after `is_mounted` is checked, and from the form rebuild around line 2348, which runs after awaits that can span an unmount. Which call raised was not captured; the traceback printed only the method.

Why it matters (priority medium: it fires at ordinary load): workers here use Textual's default `exit_on_error=True` (no worker in this file overrides it), so in the real app an unhandled worker exception ends the app with that error, not only a test run. The window is a screen closing while a summary or requirements update is in flight.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A restore-screen update that is in flight when the screen closes ends quietly: no `NoMatches` from `_sync_replacement_host`, whichever call site it comes from
- [x] #2 A test closes the screen between an inspection summary being accepted and `_sync_replacement_host` running, and is shown red on `NoMatches` before the fix, green after
- [x] #3 The f9 later-rollback node passes 3 of 3 at ordinary load and once at load 40 or more with its job's flags (amended from 80: the race fired at load 30, so ordinary load is the case that matters; one run at 40+ keeps the loaded case)
<!-- AC:END -->

## Implementation Notes

Round 32 fix round 2. One guard at the top of `BackupRestoreScreen._sync_replacement_host` (`tldw_chatbook/UI/Screens/backup_restore_screen.py`): return when the screen is not mounted or not attached. All five call sites route through it. A mounted screen still raises `NoMatches`, so a real layout bug is not hidden. The caller that raised in the f9 run was not captured (the traceback printed only the method); `_summary_ready` (line ~2348, after its awaits) is the one that does not re-check mounted state.

- Test: `Tests/UI/test_backup_restore_destinations.py::test_sync_replacement_host_after_the_screen_closed_ends_quietly`: inspects a profile archive, calls the method while mounted (slots present), removes the screen, calls it again. Red before the guard (`NoMatches: No nodes match '#backup-later-restart-note' on BackupRestoreScreen()`), green after, 5 of 5.
- **Fix round 3 (AC#1 at the delivery seam).** Review found `_summary_ready` still raising after its awaits: `NoMatches '#backup-destination-slots'` when the screen is removed during the `set_groups` await, and `MountError` when the app exits during it (the latter stopped the app, the teardown path the f9 `WorkerFailed` came from). `call_from_thread` re-raises the callback's own error in the worker thread (Textual 8: the future's exception), so `BackupRestoreScreen._deliver`, which every summary and requirements callback goes through, now catches `QueryError` and `MountError` and returns quietly only when the screen is gone (`not is_mounted or not is_attached`) or the app is closing; otherwise it re-raises. "App closing" is `app._exit` (set at once by `App.exit()`) or `app._closing` (set when shutdown begins), read from Textual 8's `app.py` and `message_pump.py`; the public `app.is_running` only turns False once `_shutdown` starts, after the window. Both are private attributes, so a Textual upgrade should recheck them. Review round 4 suggested `getattr(app, "_closing", False)` so a rename cannot raise inside the handler; that was tried and dropped, because `Tests/Architecture/test_app_string_lookup_census.py` forbids new by-name lookups on the app object (and `_closing` is not in `app_private_attrs.txt`). Plain attribute access stays: `_closing` is set in `MessagePump.__init__` and the project pins Textual `<9`.
- Tests in `Tests/UI/test_backup_restore_destinations.py`, through the real Inspect flow with a hook awaited around `set_groups`, red at 84ac87ea94 before the guard: `test_a_screen_removed_during_the_summary_update_ends_it_quietly` (`NoMatches`), `test_the_app_exiting_during_the_summary_update_exits_cleanly` (`MountError`, app stopped). Negative control `test_a_mounted_screen_missing_its_slots_container_still_raises` (a live screen with its slots container removed still ends in `WorkerFailed`) and `test_a_suspended_screen_still_gets_its_summary_update` (another screen pushed over it; `is_mounted` stays True) pass before and after. The file passes 10 of 10, five runs in a row.
- Later node, job flags (`-n 4 --timeout=300 --tb=short`), with the guard: 3 of 3 at ordinary load (08:23, 08:26, 08:29 UTC, load 5.7-7.4, call 177 / 175 / 181 s, 190-199 s total), and once with 40 busy loops added (start load 26, end 76; call 571 s, 622 s total): passed. No failure in any run after the fix.
