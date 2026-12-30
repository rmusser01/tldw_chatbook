---
id: TASK-56171
title: Backup names the file that makes a folder unavailable
status: To Do
assignee: []
created_date: '2026-12-28 23:30'
labels:
  - backup-recovery
  - windows
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On Windows, one file whose name the private-file layer refuses (`CON.txt`, `CON .txt`, `COM0.txt`) makes Backup report its whole folder as `unavailable`. The report does not name the file, so the user cannot tell what to rename, and the backup cannot be complete.

The cause is in `Backup_Recovery/file_inventory._inventory_tree`: the refusal is a `ValueError` for one child, and the outer handler turns it into one row for the root. The review of PR #4577 showed this by marking an ordinary file as a device with a monkeypatch. TASK-46332 widened the set of refused names; the behaviour itself is older.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When a folder holds a file with a refused name, the backup report names that file
- [ ] #2 The other files in the folder keep their own rows
- [ ] #3 The refused file is never opened, and the backup is still not reported as complete
<!-- AC:END -->
