---
id: TASK-43760
title: "The F9 replacement workflow's children still run on fixed budgets"
status: To Do
assignee: []
created_date: '2026-12-03 21:19'
updated_date: '2026-12-03 22:22'
labels:
- follow-up
- backup
- tests
priority: low
references:
- Tests/Backup_Recovery/test_f9_replacement_workflow.py
- Tests/Backup_Recovery/test_later_rollback_credential_ui.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 31 (TASK-43745, review round 1, 2026-12-03). The f9 later-rollback node (`Tests/Backup_Recovery/test_later_rollback_credential_ui.py::test_f9_later_rollback_requires_explicit_credential_review`) first runs the whole F9 replacement workflow through `_earn_replacement`, which is `Tests/Backup_Recovery/test_f9_replacement_workflow.py`'s own test.

TASK-43745 moved the later child onto lack-of-progress waits. The replacement workflow (`Tests/Backup_Recovery/test_f9_replacement_workflow.py`, line numbers at dev 6b4da075a2; Linux values, Windows has larger ones) still waits on fixed budgets:
- the fresh driver (`_MINIMAL_DRIVER`, lines 272-375): `asyncio.timeout` 20, 25, 25, 55, 10, 15, 25 and 90 s, and `recovery_service.wait(..., timeout=55/20/90)`;
- the seed child (`_SEED`): `asyncio.timeout(65)` and `(5)` (lines 185, 190), and `service.wait(..., timeout=15)` and `timeout=30` (lines 167, 196);
- the normal child (`_NORMAL`): three `asyncio.timeout(20)` blocks (lines 456, 464, 472);
- the ordinary reopen child (`_ORDINARY_REOPEN`): `asyncio.timeout(20)` (line 34);
- the parents: `subprocess.run(timeout=45)` for the reopen check, `timeout=110` for the seed, and a 150 s deadline for the replacement child.

At load 27-41 on 2026-12-03, two runs of the f9 later-rollback node failed in the fresh driver before the later child ran. The child printed `FRESH_REPLACEMENT_REVIEWED` and then raised `TimeoutError` from `async with asyncio.timeout(300 if sys.platform=='win32' else 55):` (line 323), the block that waits for the `backup-restore-start` worker and the replacement operation. Round 15 saw the same driver fail at load ~100 on its 20 s budget.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The replacement workflow's child waits and its parents' subprocess bounds fail on lack of progress (CPU idleness or a measured bound), not on fixed wall-clock budgets
- [ ] #2 The replacement test and the f9 later-rollback node each pass 3 of 3 at a load of 40 or more with their jobs' flags
<!-- AC:END -->
