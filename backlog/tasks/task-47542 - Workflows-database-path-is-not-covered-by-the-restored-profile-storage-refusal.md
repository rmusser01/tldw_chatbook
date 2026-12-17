---
id: TASK-47542
title: Workflows database path is not covered by the restored-profile storage refusal
status: To Do
assignee: []
created_date: '2026-12-17 16:27'
labels:
  - backup
  - workflows
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47119 (2026-12-17) refuses, before writing, a bound profile's `[database]` path change that falls outside the binding's enrolled storage. It covers the 16 keys in `profile_paths.DATABASE_PATHS`.

`[database] workflows_db_path` is outside that table. `config.get_workflows_db_path` resolves it separately, and only on first Workflows entry (`app_lifecycle.ensure_workflow_authoring`). The backup inventory declares a custom value as unsupported for Complete. On a restored profile, a write that moves it outside the restored folders is not refused. What happens when Workflows then opens has not been probed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 What Workflows does on a restored profile whose workflows database path lies outside the restored folders is measured and recorded.
- [ ] #2 Either the path is refused like the other database paths, or the task records why it is not, and the user is told when Workflows cannot open its store.
<!-- AC:END -->
