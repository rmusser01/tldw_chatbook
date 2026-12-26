---
id: TASK-48535
title: Settings restore test refuses an unchanged workspaces path
status: To Do
assignee: []
created_date: 2026-12-24 19:00
updated_date: 2026-12-24 19:00
labels:
- backup
- tests
priority: medium
references:
- tldw_chatbook/Backup_Recovery/preserved_groups.py
- Tests/Backup_Recovery/test_preserved_absent_scope.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_full_discovered_target_preserves_preferences_without_binding_absent_stores` fails on `dev` (45427609ce, macOS, `umask 077`). It checks a restore of settings only, with all other data kept. `check_preserved_group_paths` stops with `preserved_group_path_changed:workspaces`. The hidden inner error is `owner_path_changed`: an owner of the workspaces group no longer reports the same path evidence when it is discovered again, although nothing was changed. If the test is right, a settings-only restore is refused for such a profile.

On a busy Mac the test stops earlier, because its helper process has a fixed 30 seconds. With a longer limit it reaches the error above.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 It is known which owner reports different path evidence, and why
- [ ] #2 A settings-only restore of an unchanged profile passes the check for preserved groups
- [ ] #3 The test passes on `dev`, also on a slow machine
<!-- AC:END -->
