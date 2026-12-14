---
id: TASK-47112
title: Survey post-await lookups reached through helper methods
status: To Do
assignee: []
created_date: '2026-12-14 07:12'
labels:
  - ui
  - textual
  - testing
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47106's survey of the removal-window crash and the W002 census (`scripts/check_textual_worker_contract.py`) only see `query_one` calls written in the worker coroutine itself. A worker that resumes after an await and then calls a helper that queries children (`_set_status`, `_sync_controls`, `_buttons`) is invisible to both. The trace export's write-failure crash was found only by reading the code. Sites of this shape can still end the app when the user closes a view mid-operation, through Cancel, navigation's `dismiss(None)`, a raw `pop_screen()` or a parent's recompose.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A scan reports post-await lookups that worker coroutines reach through at least one level of self.<method>() calls
- [ ] #2 Every hit is triaged in the task notes against all close paths (Cancel, navigation dismiss, pop_screen, recompose)
- [ ] #3 Each fatal hit is fixed with a removal-window test that fails before the fix; non-fatal hits are fixed or filed
<!-- AC:END -->
