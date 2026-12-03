---
id: TASK-43105
title: Five native process tests are red on dev and one hangs three minutes every run
status: In Progress
assignee:
  - '@claude'
created_date: '2026-11-29 12:35'
updated_date: '2026-12-03 20:48'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
  - backup-recovery
dependencies: []
priority: low
references:
  - Tests/Backup_Recovery/test_activation_mcp.py
  - Tests/integration/test_console_terminal_lifetime.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seen at dev ad5ed69a57 (2026-11-29, macOS); none is on a pull-request lane.
- `test_activation_mcp.py`, four nodes: `test_mcp_real_stdio_admission_and_cleanup[lifecycle]` (`mcp_connection_failed`), `test_mcp_established_request_settles_before_admission_release[timeout]` (`mcp_tool_timeout`: since TASK-38582 a wire deadline keeps the session), `test_mcp_asyncio_run_shutdown_*`, and `test_mcp_failed_termination_*`, which waits for a stop that no longer comes, to its 180 s bound.
- `test_console_terminal_lifetime.py`, one node: it stops at `RecoveryRequired`; under a temporary `bootstrap_profile` marker, `ChatScreen` has no `_submit_console_native_draft`.

The six red nodes of `Tests/Chat/test_workflow_phase_wave_native.py` seen in the same runs belong to TASK-41945.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each red node has a named cause and the task notes say whether the product or the test is wrong
- [ ] #2 Every node of the two files passes, and a fixed product defect is shown red first
- [ ] #3 No node waits for its time bound on a passing run
- [ ] #4 The nodes run on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

1. Measured at the base (`-n 4`, `--timeout=420`): 5 failed, 41 passed in 240 s. The `failed_termination` node hangs to the 180 s backstop.
2. Name each cause from the child's own log and from a temporary probe of the client state. Decide product or test for each from what the product does now and from which task changed it.
3. Test fixes, each kept small (PR #3534 also edits `test_activation_mcp.py`):
   - `[lifecycle]`: the stub server declares the `tools` capability.
   - `failed_termination` and `asyncio_run_shutdown`: stop the call by cancelling it, since a deadline no longer stops it. Bound the wait for the stop attempt, so a later contract change fails at once and does not hang.
   - `test_console_terminal_lifetime.py`: run it under `@private_profile_test`, since it saves config. Send through the composer, since the screen's private submit coroutine is gone.
4. `[timeout]`: stop and report if the product, not the test, is wrong and the fix is a design choice.
5. Lanes: no PR lane runs either file. List both under "Lane entries needed".
6. Covering runs head against base, failing ids compared: both files plus `test_runtime_producer_settlement.py`, which reuses `_TRANSPORT`.
