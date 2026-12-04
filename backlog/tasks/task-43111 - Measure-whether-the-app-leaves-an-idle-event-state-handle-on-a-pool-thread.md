---
id: TASK-43111
title: Measure whether the app leaves an idle event-state handle on a pool thread
status: To Do
assignee: []
created_date: '2026-11-29 19:40'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - database
  - backup-recovery
dependencies: []
priority: low
references:
  - tldw_chatbook/Notifications/event_state_repository.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`EventStateRepository` declares `thread_cache` and no `closer`, so `run_finite_local_worker` skips it and `retire_current_thread_caches` reaches only the pausing thread. Writing, Research and the notes sync store close their settled cache in their producers' drains; events has no such step. An idle handle on a pool thread keeps a backup's drain waiting (`test_foreign_thread_cache_remains_owned_by_its_worker` pins that). Nobody has checked whether the app leaves one there. Found by TASK-41035.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The notes say, from a run of the real app on a scratch profile, whether an event-state handle is left on a pool thread after its work settles, and how long a backup pause waits for it
- [ ] #2 If it is, the handle is retired when its work settles, with a test that was red first; if not, the notes say what prevents it
<!-- AC:END -->
