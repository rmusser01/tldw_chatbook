---
id: TASK-49460
title: Console stop transcript repaints once the app has stopped
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 14:55'
labels:
  - console
  - bug
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Console tests fail now and then with `DuplicateIds: 'console-transcript-empty-state'` from the transcript's `refresh_messages`. In `test_installed_activation_rejects_stale_or_failed_owner_and_preserves_visit`, the `open-failure`, `transcript` and `overlay` cases failed 9 of 12 runs on unchanged `dev` under load. PRs that did not cause it get red checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is shown by a trace, and it is known whether the shipped app can reach it
- [x] #2 Repaints that run after the app has stopped leave the transcript's rows alone and raise nothing
- [x] #3 A deterministic test fails on the old code and passes on the new code
- [x] #4 The three cases pass over repeated runs on a loaded machine, with no `DuplicateIds`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the transcript's reconciles, removals and mounts, and the app's state, through the failing cases.
2. Write a deterministic test that repaints twice in the window the trace shows.
3. Make the smallest fix where every reconcile step already checks that it may change the DOM.
4. Repeat the three cases and run the related transcript files.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ConsoleTranscript._can_mutate_widget` now also requires `self.app.is_running`. Every reconcile step already checks this predicate before it starts and after each await, so one condition covers refresh, recompose, scrollback loading and pruning.

**Cause.** Refreshes do not overlap: `_refresh_lock` holds. A trace of the reconciles, removals and app state showed the repaints running after the app had stopped. The rejected activation rolls the chat back to empty just as the test ends. `run_test` teardown calls Textual's `App._shutdown`, which sets `_running = False` but not `_exit`, so `is_attached` stays true. It prunes the top screen first (the switcher or overlay), and the Console below keeps repainting. Textual starts no message pump for a widget mounted then. The first repaint mounted a dead empty panel, and the check after the mount stopped tracking it but could not remove it from the DOM. The queued second repaint mounted another panel with the same ID. TASK-39072.1 found the same window in the workspace tray.

**Shipped app.** `TldwCli._shutdown` sets `_exit` before Textual closes screens, so a normal quit does not reach this. A crash exit has a brief gap before `_shutdown` runs, which the new check also covers.

**Tests.** `test_repaints_after_the_app_stopped_do_not_mount_a_dead_empty_panel` repaints twice from a modal's unmount during teardown, and asserts that the app had stopped and the transcript was still attached. On `dev` `fadf070af2` it fails with the reported error through the same three lines; with the fix it passes.

**Repeat runs of the three cases (load average 95 to 155).**

- With only the repaint fix: 12 runs, 6 passed and 6 failed. None raised `DuplicateIds`. All 6 failures were `TimeoutError` from the test's own fixed waits: 3 on the 5 s wait for the switcher's results, 3 on the 3 s wait for the open to start. The same kind of `TimeoutError` also showed up once on `dev`.
- The limits now only stop a hang (30 s), for `_until`, for this test's own waits, and for every hold in the file (a hold shorter than the wait around it could fail the open for the wrong reason). A probe timed the switcher wait at 2.8 to 5.9 s of wall time and about 0.5 s of CPU, so it is slow, not stuck.
- With both changes: 6 runs, 6 passed (these carried the probe, which waits up to 60 s for the switcher; the longest wait was 5.9 s). The trace showed repaints reaching the stopped app in every one of them.

**Related files.** 12 transcript files and the workspace-tray shutdown file (marked `bootstrap_profile` by a throwaway plugin, as in TASK-39072.1) gave the same result on this branch and on `dev` `fadf070af2`: 120 tests passed on both, plus the new test here. Two tests fail on both and are not touched here: `test_console_transcript_window_reconcile.py::test_selecting_a_windowed_out_message_reveals_it_contiguously` and `test_console_workspace_tray_shutdown_rebuild.py::test_archive_confirmed_at_once_shows_default_and_exits_cleanly`. Preflight and the Ruff gate pass. The committed test limits ran the three cases twice more without the probe: 6 of 6 passed.

**Live app** (scratch profile, local fake model): empty chat, reply, new empty chat, back to the first chat, then quit straight after opening another empty chat. The panel and rows were right each time and the app exited 0.

**Not changed.** The empty panel's own queued recompose has no such check. Nothing can queue a new one after the stop, but one already queued could in theory raise the same error for `console-empty-body`; it has not been seen.

Files: `tldw_chatbook/Widgets/Console/console_transcript.py`, `Tests/UI/test_console_transcript_poll_stop_removal.py`, `Tests/UI/test_console_character_activation_presentation.py`, `backlog/docs/lessons-textual.md`.
<!-- SECTION:NOTES:END -->
