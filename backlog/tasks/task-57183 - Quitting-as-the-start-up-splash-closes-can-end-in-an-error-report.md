---
id: TASK-57183
title: Quitting as the start-up splash closes can end in an error report
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 01:00'
labels:
  - startup
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_complete_workflow_viewports[size2]` failed in UI Fast Lane (1) on PR 4553, which only touches Console code: `MountError: Can't mount widget(s) before Screen(id='_default') is mounted`, raised by the app's splash-closed handler. The UI lanes feed the required check, so this can block unrelated PRs. The error comes from the app itself, so a quit pressed just before the splash closes can end the same way.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A test makes the quit land while the splash is closing and fails with this MountError on the old code
- [x] #2 With the fix nothing raises, and no initial screen is built once the app is exiting
- [x] #3 Ordinary start-up with and without a splash is unchanged
- [x] #4 The Chunking Lab tests no longer depend on when the start-up splash closes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Force the exit flag during each wait in the splash-closed handler, in the real app.
2. Stop the handler after a wait once the app is exiting.
3. Start the Chunking Lab test app without a splash, through the `--no-splash` seam.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`on_splash_screen_closed` stops after each of its waits once the app is quitting (`_shutting_down` or `_exit`, the flags the other start-up guards check).

**Cause.** The handler checks for a quit when it starts, then waits for the splash to be removed and mounts the main UI without checking again. `App.exit` and `TldwCli._shutdown` set `_exit` while the widgets are still in place; Textual's `is_attached` then answers False and `mount` raises. Same fault as TASK-49230, TASK-47790 and TASK-36527. In CI the 7 s splash timer ran out as the 8.8 s test was closing the app. That ordering is read from the log; the test forces it.

**Can a user hit it?** From reading the code, yes: Ctrl+Q runs its clean-up in a worker, so the flag can be set while the handler waits. The window is short, and it was not reproduced by hand in a live app.

**Old code, forced:**
- quit during the removal wait: this MountError
- quit during the mount wait, or an approved quit still cleaning up: no error, but the whole initial screen is built for an app that is going away

**Chunking Lab tests.** The splash now stays up for the whole test. The plan was to start without one, but that starts the scheduler and the other start-up jobs at once: one ran while a test had `os.open` replaced and failed it (1 run in 2). With the splash held open, the scheduler and the other post-mount jobs never start.

**Checks.** The new test's four cases pass, and each fails without the guard it covers. The splash, served start-up, Lab, size-limit and CI lane tests pass, and so does preflight.

Files: `tldw_chatbook/app.py`, `Tests/UI/test_screen_navigation.py`, `Tests/UI/test_chunking_lab_screen.py`, `Tests/UI/test_chunking_lab_recovery_flow.py`, and the UI lane census with its floor.
<!-- SECTION:NOTES:END -->
