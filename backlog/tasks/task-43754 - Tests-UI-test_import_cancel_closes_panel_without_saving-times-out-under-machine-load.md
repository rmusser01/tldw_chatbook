---
id: TASK-43754
title: "Tests/UI test_import_cancel_closes_panel_without_saving times out under machine load"
status: Done
assignee:
- '@claude'
created_date: '2026-12-03 08:16'
updated_date: '2026-12-03 16:22'
labels:
- follow-up
- tests
- flaky
- ui
priority: low
references:
- Tests/UI/test_mcp_workbench.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seen in PR #3859's local gate (dev b6af34c6f1) at a load average of about 28: `Tests/UI/test_mcp_workbench.py::test_import_cancel_closes_panel_without_saving` failed with "No nodes match '#mcp-import-cancel'". It passed 3 of 3 alone on the same tree. Recorded in review round 1 of TASK-33621.209 (2026-12-01).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test waits for the import panel's Cancel button before pressing it, or its cause under load is named with evidence
- [x] #2 It passes in a gate at a load average of about 30
<!-- AC:END -->

## Implementation Plan

1. Reproduce "No nodes match '#mcp-import-cancel'" with a forced delay, and find which hop one pause does not cover.
2. Wait for the panel's Cancel button (and the shown form) by pause rounds before pressing it, in one helper the file's openers share.
3. Soak under load.

## Implementation Notes

Round 31 (ci stream).

- **Race (evidence).** Opening the panel is a chain: the click's `Button.Pressed` handler in `MCPServersMode` posts `ImportServersRequested`, which the workbench handles by awaiting `show_import` (remove, mount, display). The test pressed Cancel after one `pilot.pause()`. A pause waits only for the messages queued when it starts (`_wait_for_screen`) and then for `wait_for_idle(0)`, which returns once the process used under 1 ms of CPU in a 20 ms sleep: a CPU-starved process reads as idle. So under load the pause can return before the request message reaches the workbench.
  - Forced reproduction: deferring that post by a 0.3 s timer (temporary product edit, reverted) gives the gate's exact error, `NoMatches: No nodes match '#mcp-import-cancel'`. The same delay fails all five tests of the file that open the panel this way (5 failed, 4 passed of `-k import_`).
  - A delay inside `show_import` does not reproduce it (the pause waits for a running handler), which is why the race is in the hop, not the mount.
- **Fix (test).** `_open_import_panel(app, pilot)` clicks Import and waits, by up to 200 pause rounds (event-loop progress, not wall time), until `#mcp-import-cancel` exists and the form container is shown. The five openers in `Tests/UI/test_mcp_workbench.py` use it; their assertions are unchanged. With the forced delay: 9 of 9 `-k import_` pass.
- **AC#2 soak** (`-n 4`, process count 1,130-1,134, load 25-31): the five tests 40 times each, 200 passed in 79 s.
- Not changed: `Tests/UI/test_mcp_import_pending_file_drafts.py` opens the panel the same way twice (a different host app); not seen red, left as is.
- Overlap: open PRs #3942 (hunk at line 11496) and #3860 (line 3491) edit other parts of this file; this change touches lines 2905-3080 only.

File: `Tests/UI/test_mcp_workbench.py`.
