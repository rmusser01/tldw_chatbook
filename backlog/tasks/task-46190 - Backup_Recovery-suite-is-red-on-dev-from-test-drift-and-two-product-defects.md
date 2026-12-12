---
id: TASK-46190
title: Backup_Recovery suite is red on dev from test drift and two product defects
status: In Progress
assignee: []
created_date: '2026-12-12 09:07'
labels:
  - backup-recovery
  - dev-red
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
About 110 Tests/Backup_Recovery nodes fail on dev. Another session measured them on dev 3a9adfec6a: 119 failed and 15 errors in its 340 nodes at -n 4, 3 of them EPERM. The same ids on dev 87e7233194 gave 96 failed and 15 errors with no EPERM (2026-12-12). No PR lane runs most of these files, so their reds sit on dev unseen and hide any real Backup_Recovery regression.

Grouped by cause, the reds are a mix:
- test doubles that predate attributes the product now reads (a restore plan without `retained_configs`, a `run_worker` stub that returns nothing);
- tests that still call removed methods or count reads a newer feature also makes;
- product defects: the MCP restored-root review dialog renders its message as markup, and the change-review provider's database reads keep a worker handle open.

Each node needs its own cause. This task tracks the burn-down batch by batch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every Backup_Recovery node red on dev 87e7233194 is either green, or points to a filed task that names its product defect or owner decision
- [ ] #2 Each test-side change re-pins to a deliberate product change and cites the commit; no assertion is weakened
- [ ] #3 Each product fix has a regression test that fails without it
<!-- AC:END -->
