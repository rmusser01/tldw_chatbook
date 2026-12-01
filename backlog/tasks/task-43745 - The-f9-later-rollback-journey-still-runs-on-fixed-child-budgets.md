---
id: TASK-43745
title: "The f9 later-rollback journey still runs on fixed child budgets"
status: To Do
assignee: []
created_date: '2026-11-30 23:42'
updated_date: '2026-11-30 23:42'
labels:
- follow-up
- backup
- tests
priority: low
references:
- Tests/Backup_Recovery/test_later_rollback_credential_ui.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (TASK-41116), which re-admitted `Tests/Backup_Recovery/test_later_rollback_credential_ui.py::test_f9_later_rollback_requires_explicit_credential_review` after 3 of 3 passes with the owner-suite job's flags at load 14-17. Its review round moved it to the "Backup_Recovery recovery and first-binding suites" job. That job is nightly-only under tiered CI; it ran on pushes to dev while tiering was off. Its call took 271-287 s there.

The node still runs on fixed budgets:
- its child subprocess gets `timeout=300` (the comment says Linux measured 189 s);
- the child's script waits with fixed `asyncio.timeout(...)` values of 1-65 s, and `recovery_service.wait(..., timeout=20..120)`.

In round 15, at load ~100, it failed on the restart driver's 20 s timeout. Round 15 replaced the other owner-suite children's fixed budgets with a CPU-idleness wait (`_wait_while_busy`). The job is not required, so a red there is visible without blocking a merge.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The child's waits and the parent's subprocess timeout fail on lack of progress (CPU idleness or a measured bound), not on fixed wall-clock budgets
- [ ] #2 The node passes 3 of 3 at load 80 or more with the job's flags
<!-- AC:END -->
