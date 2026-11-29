---
id: TASK-43105
title: Eleven native process tests are red on dev and one hangs three minutes every run
status: To Do
assignee: []
created_date: '2026-11-29 12:35'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
  - backup-recovery
dependencies: []
priority: low
references:
  - Tests/Backup_Recovery/test_activation_mcp.py
  - Tests/Backup_Recovery/test_workflow_phase_wave_native.py
  - Tests/integration/test_console_terminal_lifetime.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seen at dev ad5ed69a57 (2026-11-29, macOS); none is on a pull-request lane.
- `test_activation_mcp.py`, four nodes: `test_mcp_real_stdio_admission_and_cleanup[lifecycle]` (`mcp_connection_failed`), `test_mcp_established_request_settles_before_admission_release[timeout]` (`mcp_tool_timeout`: since TASK-38582 a wire deadline keeps the session), `test_mcp_asyncio_run_shutdown_*`, and `test_mcp_failed_termination_*`, which waits for a stop that no longer comes, to its 180 s bound.
- `test_workflow_phase_wave_native.py`, six nodes. Causes not traced.
- `test_console_terminal_lifetime.py`, one node: it stops at `RecoveryRequired`; under a temporary `bootstrap_profile` marker, `ChatScreen` has no `_submit_console_native_draft`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each red node has a named cause and the task notes say whether the product or the test is wrong
- [ ] #2 Every node of the three files passes, and a fixed product defect is shown red first
- [ ] #3 No node waits for its time bound on a passing run
- [ ] #4 The nodes run on a pull-request lane, or the task notes say why not
<!-- AC:END -->
