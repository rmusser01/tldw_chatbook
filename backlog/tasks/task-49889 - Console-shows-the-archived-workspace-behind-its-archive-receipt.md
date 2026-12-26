---
id: TASK-49889
title: Console shows the archived workspace behind its archive receipt
status: In Progress
assignee: []
created_date: '2026-12-26 17:45'
updated_date: '2026-12-26 17:45'
labels:
  - console
  - bug
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Archiving the active workspace from the Console switcher switches to Default, but the Workspaces section behind the "Workspace archived" receipt keeps naming and listing the archived workspace until the receipt is closed. The receipt stays open until the user acts on it, so the screen contradicts it for as long as it is open. `test_archive_confirmed_at_once_shows_default_and_exits_cleanly` (TASK-39072.1) fails on every run because of this, and `test_archive_flow_confirms_and_falls_back_to_default` waits for a refresh that cannot run while the receipt is open.

A second Console test, `test_selecting_a_windowed_out_message_reveals_it_contiguously`, also fails on dev. Its file cannot read the settings under the per-test profile, and with that solved the test still passes or fails depending on when it reads the transcript.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After the active workspace is archived, the Workspaces section shows Default while the archive receipt is still open.
- [x] #2 The archive test and the lifecycle test of the same flow pass over repeated runs.
- [x] #3 The transcript window tests run under the profile CI gives them, and the reveal test passes over repeated runs whether or not an earlier chunk has loaded.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both failures on unmodified dev and trace what the tray and the transcript window do.
2. Check in the real app what archiving the active workspace shows.
3. Make the smallest fix for each, then run the affected files and repeat the two tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Archive: the app was wrong.** The archive switched the registry and the session to Default, but the rail was only updated by the full Console sync, started just after the receipt opens. Since 40dc6c053a (on dev since PR 3345, 2026-12-24), `on_screen_suspend` holds that sync while anything covers the Console, so it waited for the receipt to close. In the real app on unmodified dev the rail still read "Workspace 1" 16 s after the archive, and "Default" once the receipt closed. `_complete_archive` now calls `_sync_console_workspace_context()` itself, as rename and create do. The tab strip, transcript and status row behind the receipt still wait for it to close; holding those is what 40dc6c053a set out to do.

The two controller doubles in the workspace archive tests gained that method. `_wait_for_console_sync` in the lifecycle test no longer waits for a sync that is held under a modal: nothing is running then. That test failed the same way on unmodified dev.

**Reveal: the test was wrong, twice.**
- 12 of the file's 15 tests failed with `RecoveryRequired: raw_source_selection_changed`, because `Tests/conftest.py` moves the config for each test unless it is marked `bootstrap_profile`. That does not depend on the caller's environment, so CI is affected too. The file is now marked.
- Selecting `m10` scrolls it to the top, which is the scroll-back boundary, so the transcript loads one more earlier chunk (first row `m10`, then `m0`). A trace of 10 runs found `m10` on top in 5 first reads and the chunk half mounted (295 of 300 rows) in the other 5. Every run ended with all 300 rows and `m10` still at the top of the view. The test now waits, bounded, until the mounted rows are exactly the window through the newest message, with the window starting at or above `m10`.

**Evidence (macOS, base a475cb983f, scratch profile, load about 100).** Archive test: 2 of 2 plain or traced runs failed before, 6 of 6 passed after. Reveal test: 10 of 10 after. Lifecycle archive test: failed 1 of 1 on dev, 4 of 4 after. Whole files after the change: tray shutdown 2 passed, transcript window 15 passed, the two workspace archive files 47 passed.

Files: `tldw_chatbook/UI/Console_Modules/workspace.py`, five files under `Tests/UI/`, and `backlog/docs/lessons-console-wiring.md`.
<!-- SECTION:NOTES:END -->
