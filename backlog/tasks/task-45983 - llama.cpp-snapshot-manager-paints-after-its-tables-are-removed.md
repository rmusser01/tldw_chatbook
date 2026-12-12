---
id: TASK-45983
title: llama.cpp snapshot manager paints after its tables are removed
status: Done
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
- [x] #1 A paint that fires while the manager is being removed does nothing and raises nothing
- [x] #2 A test drives a paint during removal and fails without the fix
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** When a node is removed, Textual's `App._prune` marks it and every descendant `_pruning` straight away, then removes the children asynchronously. Until the manager's own unmount clears `_attachment`, it is still `is_mounted`. A paint in that window, from the service subscription, the 1-second elapsed timer, `on_resize` or a finishing `_refresh`, passed the old guard, and `query_one("#snapshot-slots")` raised `NoMatches`.

**Fix.** `_paint`, `_paint_elapsed` and `_refresh`'s publish step all go through one predicate, `_paintable()`: mounted, still attached to its service, and not pruning. The `_pruning` check follows the same guard in `tldw_chatbook/__init__.py`.

**Test.** `Tests/UI/test_llamacpp_snapshot_manager.py::test_a_paint_during_removal_does_nothing`:
- starts a real `remove()`, which marks the manager pruning while it is still mounted;
- makes `query_one` raise `NoMatches`, as it does once the tables are pruned;
- runs both paints;
- waits for the removal to finish.

Without the fix it fails with that `NoMatches`; with it, it passes 3 of 3 serially.

**Checks.** On #4109's head d22a6dd0b2, which gives this file its bootstrap-profile marker, the whole file passed 20 of 20 twice at -n 4. An earlier run's one setup error was `private_sqlite_helper_unavailable`, which comes from the environment under load.

This may account for some of TASK-45972's intermittent failures in this file; that task stays open on its own evidence.
<!-- SECTION:NOTES:END -->
