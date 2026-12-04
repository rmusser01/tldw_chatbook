---
id: TASK-43110
title: Backup child scripts drain once, carry fixed watchdogs, and four nodes are red untraced
status: To Do
assignee: []
created_date: '2026-11-29 19:40'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
  - backup-recovery
dependencies: []
priority: low
references:
  - Tests/Backup_Recovery/test_generated_media_lifetimes.py
  - Tests/Backup_Recovery/test_generated_media_capture.py
  - Tests/Backup_Recovery/test_console_video_lifetime.py
  - Tests/Backup_Recovery/test_runtime_complete_capture.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-41034 fixed the rag capture child, whose single `pause.drain(...)` raced an attention read that `monitor_app` revisits. What it left, measured on dev f25b733e25:
- `test_generated_media_lifetimes.py` still drains once, twice over, after `retire_local_caches()`.
- Fixed `call_later(N, cancel.set)` watchdogs fail runs that are only slow: 20 s in `test_generated_media_capture.py`, 60 s in `test_runtime_owner_capture.py`, and the ones in `test_temporary_media_capture.py`. Seven nodes failed that way at load 35 to 58.
- `test_console_video_lifetime.py` x2 (`needs_user_save_discard`) and `test_runtime_complete_capture.py` x2 (`storage_scope_not_enrolled`, and the `preview.issues` assertion) are red and untraced.
- `test_collections_legacy_recovery.py` x1 and `test_project_index_recovery.py` x2 are red and leave leases that fail `test_finite_db_retirement.py` in the same worker. `test_agent_runs_db.py` x3 does too; its cause is TASK-41062's.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each child that drains after `retire_local_caches()` drains as `monitor_app` does, with a bound
- [ ] #2 A watchdog ends a run that is stuck, not one that is slow, and still bounds it
- [ ] #3 Each untraced red has a named cause (test drift with its commit, or a product defect fixed with a test that was red)
- [ ] #4 A failing test in these files leaves no live lease behind
<!-- AC:END -->
