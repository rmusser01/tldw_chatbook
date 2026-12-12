---
id: TASK-45983
title: llama.cpp snapshot manager paints after its tables are removed
status: To Do
assignee: []
created_date: '2026-12-12 07:13'
labels:
  - bug
  - ui
  - llm-management
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`LlamaCppSnapshotManager._paint` (`tldw_chatbook/Widgets/llamacpp_snapshot_manager.py`) runs from a service subscription and a 1-second timer. It checks `is_mounted` and then calls `query_one("#snapshot-slots", DataTable)`, which can raise `NoMatches` while the widget is being removed and its children are already gone. Found under TASK-45973: two size-matrix nodes failed once at -n 4 with that `NoMatches` as the matrix left the model-management destination. Attributed by reading; seen in one run only. It may also explain some of TASK-45972's intermittent llama.cpp snapshot manager UI failures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A paint that fires while the manager is being removed does nothing and raises nothing
- [ ] #2 A test drives a paint during removal and fails without the fix
<!-- AC:END -->
