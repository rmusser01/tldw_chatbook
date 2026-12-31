---
id: TASK-62624
title: 'The MCP settlement test expects a teardown that a timed-out call no longer starts'
status: To Do
assignee: []
created_date: '2026-12-30 08:45'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-30 by running every backup test file that no workflow names (table: `backlog/docs/backup-tests-without-a-job-2026-12-30.md`, dev 0dd8cc6063).

**Side: the test.**

**Evidence.** `Tests/Backup_Recovery/test_activation_mcp.py::test_mcp_cancelled_settlement_task_retains_native_custody` fails with `TimeoutError` while it waits for the session's clean-up to begin (three times out of three, also alone on a calm machine).

**Cause.** The test lets a tool call run into its deadline and expects the session to be torn down. By rule (TASK-38582, TASK-43105) a deadline on a healthy connection now ends only that call, and the session stays up. The clean-up that the test wants to cancel never starts.

**Proof.** With the connection reported as not healthy, for one run and only in memory, the test passes.

**Direction:** start the clean-up by a real connection failure, for example a cancelled call or a closed pipe. The test's subject, a cancelled clean-up that must keep its locks until the child has ended, is still worth a test.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test passes on dev and reaches the clean-up without a replaced health check
- [ ] #2 It still proves that a cancelled clean-up keeps the locks until the child has ended
<!-- AC:END -->
