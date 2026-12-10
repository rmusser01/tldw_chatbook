---
id: TASK-45640
title: Fleet-wake child settlement reads AgentRuns outside the tracked call path
status: To Do
assignee: []
created_date: '2026-12-10 05:41'
labels:
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: low
references:
  - tldw_chatbook/Chat/console_fleet_wake.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45340 and TASK-45341 made Console disposal account for every fleet-wake AgentRuns call: each call is registered, AgentRuns is not retired while one is registered, and no call starts after the AgentRuns fence. One read is still outside that path.

A child settlement (`on_child_settled` or `on_fleet_drained`, which may run on a child thread) goes through `ConsoleFleetWakeCoordinator._intake`. When it excludes a child, it calls `_discard_pending_results(..., clear_attention=True)`. If the conversation is then idle, that method reads `undelivered_wake_runs` from AgentRuns synchronously, without `run_owned_db_call` and without registering the call. Its only guard is a `_disposed` check taken under `_registry_lock`, and the lock is released before the read. So disposal can set the fence and retire AgentRuns while the read runs. When the same method is reached from `_rows_for`, it already runs inside a registered call, so only the settlement path is uncovered.

Found in TASK-45340's review; not reproduced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 AgentRuns is never retired while a child settlement's attention read runs, and that read does not start after the AgentRuns fence
- [ ] #2 A test holds that read across Console disposal and shows AgentRuns is not retired under it; it is red before the fix
- [ ] #3 Outside disposal, an excluded child still clears the conversation's unseen-completion attention exactly when AgentRuns has no undelivered wake run for it
<!-- AC:END -->
