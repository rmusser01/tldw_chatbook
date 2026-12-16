---
id: TASK-47107
title: llama.cpp snapshot service lets one raising listener fail its operation
status: To Do
assignee: []
created_date: '2026-12-14 03:16'
labels:
  - llm-management
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`LlamaCppSnapshotService._notify` (`LLM_Management/snapshot_service.py:537-540`) calls its listeners in a plain loop. One raising listener stops the others and propagates into the service's own task. TASK-45983's review traced two effects by reading the code:
- Inside `_operate`, a raise from `_phase` is caught by `except Exception` (:399-401). The operation is then marked `operation_failed`, or `outcome_unknown` once submitted, although the snapshot save itself may have succeeded. Before TASK-45983, leaving the Models screen mid-save made the snapshot manager raise `NoMatches` there.
- From `_initialize`, the exception lands in `_llamacpp_snapshot_setup_task`, which app shutdown awaits (`app_lifecycle.py:786-788`).

A UI listener's failure should not change the recorded outcome of a server-side operation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test with a raising listener shows the operation's recorded outcome is unchanged and the other listeners still run, and fails before the fix
- [ ] #2 A listener failure is logged without leaking paths or credentials
<!-- AC:END -->
