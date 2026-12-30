---
id: TASK-49265
title: Console quit cannot close the agent run database while a trace is being built
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 18:45'
updated_date: '2026-12-25 18:45'
labels:
  - console
dependencies: []
references:
  - tldw_chatbook/UI/Console_Modules/review_selection.py
  - tldw_chatbook/UI/Screens/trajectory_screen.py
  - tldw_chatbook/UI/Console_Modules/view_workers.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening a trace, and the live rebuilds of an open trace, read the agent run database on a thread that quit neither cancels nor waits for (worker groups `trajectory-launch` and `trajectory-live`). Quitting during one leaves that database open until the process ends, which the app only logs. In a test it is a clean-up error, `sqlite_retirement_incomplete:AgentRuns`. TASK-49264 fixed the same fault for the run-log reads. This one was found by reading the code and has not been reproduced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Quitting while a trace is being opened waits for its read, then closes the agent run database
- [x] #2 Quitting while an open trace is rebuilding waits for its read, then closes the agent run database
- [x] #3 A closing Console starts no new trace read
- [x] #4 A test holds each read during quit and fails without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Hold a real AgentRuns read in each path (open, live rebuild, retry) during the app's own quit step, and see the refused close.
2. Start those reads through the TASK-49264 helper, under a name that fits both kinds, and add their groups to the quit drain.
3. Refuse new trace reads once the Console is closing, and skip a read cancelled while queued.
4. Switch off each half of the fix in turn to show the test needs it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Quit now waits for a trace being opened or rebuilt, then closes the agent run database (AgentRuns). A closing Console starts no trace read. Built on TASK-49264.

**Cause, reproduced.** `trajectory-launch` and `trajectory-live` were `thread=True` workers outside the quit drain. With a real AgentRuns read held, the app's own quit step (`_shutdown_console_runtime`) refused the close with `sqlite_retirement_incomplete:AgentRuns` for opening, for a live rebuild and for a retry.

**Change.**

- `run_log_read_to_end` now serves both kinds of read, so it is renamed `agent_runs_read_to_end`. The three trace starts use it, and both groups are in `view_workers._GROUPS`.
- The drain reads the App's whole worker manager, not one screen's, so it already reached the trace screen's workers once their group was listed.
- Every trace read goes through one `build()`. It returns None once `_agent_runs_reads_closed` says the Console is closing, which covers the open trace's polls and retries.
- A read cancelled while queued reads nothing, and a trace whose launch was cancelled is not shown. As a result, pressing `y` twice quickly opens one trace instead of two.

**Evidence, 2026-12-25, on dev `4588596edd` plus PR 4439 (`853cfd98cc`).** `test_quit_waits_for_a_running_trace_read_then_closes_agent_runs` fails for all three reads before the fix. It also fails for all three with only the groups removed, only the join removed, or only the closing check removed.

**Local review (Opus).** Nothing blocking. Added after it: the cancel check moved to the UI thread, where the trace is shown, and the test checks the order of events instead of a clock.

**Not changed.** Quit waits for the whole trace build, so a very long conversation can delay it; the exit watchdog still bounds it. Stopping a build between its sources is possible if that is ever noticed.

`wiring.py` grows by one line, inside its size budget.

**Rebased 2026-12-27 onto dev `e78891a8fa`.** The drain list and its test also gained dev's `console-outputs`; both sides are kept.
<!-- SECTION:NOTES:END -->
