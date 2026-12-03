---
id: TASK-43752
title: "Dev: test_backup_owner_inventory's census misses the File Notes persistence producers"
status: To Do
assignee: []
created_date: '2026-12-03 08:16'
updated_date: '2026-12-03 08:16'
labels:
- follow-up
- tests
- architecture
- backup
priority: low
references:
- Tests/Architecture/test_backup_owner_inventory.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Recorded in review round 1 of TASK-33621.209 (2026-12-01); not fixed there. `Tests/Architecture/test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row` fails on plain dev 8da2c0d154 with "Persistence producer census changed: 8 added, 7 gone". The File Notes changes of #3868 and #3874 (`file_notes_service.py`, `file_notes_replica.py`) added persistence producers without updating the owner census rows.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The census names every File Notes persistence producer with a reviewed owner row
- [ ] #2 The test passes on dev
<!-- AC:END -->
