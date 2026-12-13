---
id: TASK-46529
title: Check whether a running --serve process refuses every backup
status: To Do
assignee: []
created_date: '2026-12-13 22:20'
labels:
  - backup-recovery
  - web-server
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-46524, read from code and not run. The `--serve` parent takes startup admission at import (`Web_Server/serve.py:12-14`, `admit_startup()`) and keeps it for the life of the process. That admission holds a shared lock (`Backup_Recovery/admission.py:675`: LOCK_SH for ordinary use, LOCK_EX for maintenance), and nothing in `Web_Server/` yields to a maintenance request or takes a local pause. A backup from a textual-serve child, or from a separate desktop app on the same profile, may then wait out its deadline and refuse while the server runs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test with a serve-like process holding startup admission shows whether a desktop capture on the same profile is admitted
- [ ] #2 If it is not, the serve process yields to the backup, or the refusal tells the user that the running server must stop first
<!-- AC:END -->
