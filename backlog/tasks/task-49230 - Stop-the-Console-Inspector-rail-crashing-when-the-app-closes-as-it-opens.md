---
id: TASK-49230
title: Stop the Console Inspector rail crashing when the app closes as it opens
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 18:50'
labels:
  - console
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_a_partial_tray_row_shows_partial_before_a_long_title[211x44]` failed in UI Fast Lane (13) on a PR that does not touch the Console: `MountError: Can't mount widget(s) before _InspectorOuterBody(id='console-inspector-rail-body') is mounted`. The UI lanes feed the required check, so this can block unrelated PRs. The error is raised by the app itself, so quitting can end in a crash report too.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The state that raises is measured, not inferred, and it is recorded whether a user can reach it
- [x] #2 A test forces that state and fails with this MountError on the old code
- [x] #3 On the new code nothing raises, and the Tools section appears exactly once, directly after Agents, the next time the rail opens
- [x] #4 The other mounts in the same rail are checked for the same fault
- [x] #5 The CI test no longer depends on the rail opening within a fixed half second
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Sample the rail on every event-loop tick through start-up, recompose, removal, exit and shutdown, and record which state would raise.
2. Force that state in a test through the real rail-opening path.
3. Guard the lazy mount the way the rail's other methods are guarded; make the CI test wait for its row to be laid out.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ensure_tools_section` returns early once the rail reads as detached or is being pruned, the guard the rail's other methods already use. The CI test waits for its row to be laid out.

**Cause.** The rail was not still composing and was not being replaced. Sampled on every loop tick, compose, recompose, rail removal and a plain Textual shutdown never reach a state that raises: the body reads as attached until its prune flag is set, and then `mount` returns quietly. The one state that raises is after `app._exit` is set. `TldwCli._shutdown` (and `App.exit()`) sets it while the DOM is still whole, and Textual's `is_attached` then answers False for every node. `is_mounted` never clears, so the old check let the mount through. Same fault as TASK-47790 (commit b021a4f30b) and TASK-36527.

**What failed in CI.** The MountError was the second failure. The test waited a fixed half second for the Inspector rail to open itself; on a slow runner it had not, so `find_widget` raised `NoWidget`. The test then ended, and the late rail opening ran during shutdown. Forced by holding the rail's auto-open back:
- old code, old test: `NoWidget`, then this MountError, as in CI
- new code, old test: `NoWidget` still
- new code, new test: passes

**Can a user hit it?** Not by staging a source while the Console starts; the app must already be closing. Quitting while the rail is about to open could print an error report instead of quitting cleanly (the process exit code does not change). That is read from the code, not reproduced in a live app.

**The Tools section still appears.** An exit is final, so nothing has to be mounted afterwards. For a rail recompose, `_mount_tools_section` is set before the guard and compose reads it. The test lifts the exit flag, opens the rail again and finds the section once, directly after Agents.

**Other mounts in the rail.** There are two, and both are safe.
- The live-work card swap (`ChatScreen._apply_console_live_work_card_swap`) is a plain `mount`. It had this fault, fixed in b021a4f30b: attachment is checked again after its last await. `test_live_work_card_swap_stops_when_the_app_exits_mid_swap` covers it.
- The Tools list rebuild (`console_tools_inspector_section.py`) uses `mount_all`, which returns quietly when the app is exiting; plain `mount` does not. Checked by exiting in the middle of a rebuild on the old code.

Files: `UI/Console_Modules/right_rail.py`, `Tests/UI/test_console_tools_inspector_wiring.py`, `Tests/UI/test_console_live_work_handoffs.py`.
<!-- SECTION:NOTES:END -->
