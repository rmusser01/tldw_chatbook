---
id: TASK-46504
title: A cancelled startup-merge worker no longer holds a storage lease while its native query runs
status: To Do
assignee: []
created_date: '2026-12-12 21:00'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while burning down TASK-46190 on 2026-12-12 (branch arch/bl-br-reds, dev 02768d14b8).

**Evidence.** `Tests/Backup_Recovery/test_merged_startup_worker_retirement.py::test_startup_worker_retires_own_native_handle[cancel-collections|cancel-offline]` cancels the awaiting task while the worker thread is inside its real query (the test holds it at `release`). The test then requires a live storage lease whose `resource_thread` is that worker thread (script line 120: `assert any(lease.resource_thread is observed[0][2] for lease in storage._live_leases)`). None exists. The other outcome routes of the same test pass. Not probed further: whether the lease was released early (a defect: native work would run without admission) or is now attributed to another thread or owner (test drift).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause is recorded: a lease released before the native query ends (a product defect, fixed with a red test) or a changed lease attribution (the test re-pinned with the product commit cited)
- [ ] #2 Both cancel routes pass, and a control shows the test fails when the worker's lease is released before its native query finishes
<!-- AC:END -->
