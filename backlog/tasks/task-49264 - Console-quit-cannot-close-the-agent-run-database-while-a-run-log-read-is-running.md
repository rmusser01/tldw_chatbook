---
id: TASK-49264
title: Console quit cannot close the agent run database while a run-log read is running
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-25 18:20'
updated_date: '2026-12-25 18:20'
labels:
  - console
  - tests
  - ci
dependencies: []
references:
  - tldw_chatbook/UI/Console_Modules/view_workers.py
  - tldw_chatbook/UI/Console_Modules/agent.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_pending_interrupt_projection.py::test_held_projection_failure_retires_workers[clear]` sometimes passes and then fails in clean-up with three errors, the first being `sqlite_retirement_incomplete:AgentRuns`. It fails required UI lanes of unrelated PRs (UI Fast Lane 14, run 51721993778, 2026-12-25).

The cause is in the app. After a chat switch the Console checks, on a thread, whether the chat has an agent run log to show. That check reads the agent run database. Quit waits for the Console's other background reads before it closes that database, but not for this one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Quitting while a run-log check, the run-log viewer's first page or one of its later pages is being read waits for that read, then closes the agent run database
- [x] #2 A closing Console starts no new run-log read
- [x] #3 A run-log read held at the end of the failing test gives the three clean-up errors before the change and none after it
- [x] #4 A run-log read that never finishes still fails that test
- [x] #5 No test assertion is removed or weakened
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Record every agent run database close, its caller and what is still in use; hold reads at the end of the failing test.
2. Write a failing test for the read that escapes.
3. Join that read at quit and close its admission.
4. Run the affected files, the held-read reproduction and a never-ending read.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Quit now waits for the Console's run-log reads before it closes the agent run database (AgentRuns), and a closing Console starts none.

**Cause.** `_probe_console_agent_run_log` read AgentRuns in a `thread=True` worker in the group `run-log-availability`. That group was not in `view_workers._GROUPS`, so `_shutdown_console_runtime` neither cancelled nor joined it. Adding the group alone would not help: cancelling a `thread=True` worker ends the worker, not its thread. The log viewer's first page (group `default`) and later pages (`run-log-page`) had the same fault.

**Change.** The three reads start through `run_log_read_to_end`, which uses the existing `run_owned_db_call_to_end` to end a cancelled worker only after its thread. Their groups are in the quit drain. `_attached_run_log_bridge` returns None once the Console is closing.

**Evidence, on dev `4588596edd` and on this branch, 2026-12-25.**

- Every AgentRuns close was logged with its caller. With all reads held at the end of the failing test, the badge and history reads were waited for at quit; the run-log check was not.
- With only that check held for 6 s: dev gives the three CI errors, and this branch passes. The app's own quit is refused first, before either fixture.
- With it held for longer than the test's limit, this branch still fails, with the same retirement errors.
- The CI log does not name its read, so that CI hit this one is inferred.

**Can a user hit it?** Yes. The real app, in a scratch profile with that read slowed to 6 s, was quit with Ctrl+Q during a read. On dev AgentRuns was not closed; on this branch quit waited and closed it. Both exited normally: the app only logs the refusal, and the handle closes with the process (ADR-225). No data loss was seen or is expected from a read.

**Why not the shared fixture.** The app's own quit skipped the same read, so draining it in a fixture would hide the fault.

**Tests.** `test_quit_waits_for_a_running_run_log_read_and_starts_no_other` fails on dev for both reads. Two existing tests needed new set-up, with their assertions kept: the paging test now expects the closed viewer's worker to be listed as cancelled until its read ends, and the agent rail test drops a worker it never starts.

**Local review (Opus).** Added after it: a read cancelled while still queued now reads nothing, and the paging test waits for the cancellation it asserts.

**Not changed.** The trace viewer's reads have the same fault: `trajectory-launch` (`review_selection.py`) and `trajectory-live` (`trajectory_screen.py`, two places). Filed as TASK-49265. `test_console_agent_controller.py` fails 5 of 7 with `console_execution_busy`, with the same five failing on dev. They also fail one at a time (all five tried here, one on dev), so it is not this change.
<!-- SECTION:NOTES:END -->
