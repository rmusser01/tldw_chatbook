---
id: TASK-45881
title: Backup-Recovery participant lifetime tests fail when run beside Console and MCP files
status: To Do
assignee: []
created_date: '2026-12-11 08:14'
labels:
  - follow-up
  - flaky-test
  - backup-recovery
dependencies: []
priority: medium
references:
  - Tests/Backup_Recovery/test_raw_participant_lifetimes.py
  - Tests/Backup_Recovery/test_settings_file_participant_lifetimes.py
  - Tests/Backup_Recovery/test_async_file_participant_lifetimes.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev 30a292cb5d, three Backup_Recovery participant lifetime files pass when run on their own: 127 of 127 at `-n 4`, under load 54-65. Run at `-n 4` together with ten Console, Chat and MCP files (the 15-file set of PR #4081's check), 29 of their nodes fail under load around 70:
- 19 in `test_raw_participant_lifetimes.py`;
- 7 in `test_settings_file_participant_lifetimes.py`;
- 3 in `test_async_file_participant_lifetimes.py`.

(The same run's 7 failures in `test_raw_related_source_preparation.py` are known dev reds that TASK-45830 fixes, not this problem.) Most fail on bare `assert False` or count checks such as `0 == 1` and `3 == 1`. The three files failed the same way on TASK-45830's branch (PR #4081), so it is not that branch's doing.

It is not yet known whether the cause is state that a Console, Chat or MCP test leaves in the same xdist worker (for example module-level participant or lease registries), or plain load. Any lane or local run that mixes these files is affected. That makes a real Backup-Recovery regression hard to tell from noise.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause is named: either the earlier test and the state it leaves that the participant tests read, or load alone, shown by the same failures at the same load without the other files
- [ ] #2 If state leaks, the test or product that leaks it cleans up, or the participant tests stop depending on it, and the mixed 15-file run passes these three files under load
- [ ] #3 If load alone causes it, the timing the tests depend on is named and each test waits for its condition rather than a wall-clock bound
<!-- AC:END -->
