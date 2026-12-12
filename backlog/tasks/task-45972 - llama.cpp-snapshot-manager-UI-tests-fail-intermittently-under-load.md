---
id: TASK-45972
title: llama.cpp snapshot manager UI tests fail intermittently under load
status: To Do
assignee: []
created_date: '2026-12-12 01:25'
labels:
  - testing
  - flaky
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: medium
references:
  - Tests/UI/test_llamacpp_snapshot_manager.py
  - tldw_chatbook/LLM_Management/snapshot_service.py
---

## Description

Found by TASK-45926 (2026-12-11, base dev 82280a724f, macOS, load average 21-33). `Tests/UI/test_llamacpp_snapshot_manager.py` failed every mounted test at setup with the config redirect (`raw_source_selection_changed`), on dev and in CI's dev smoke. TASK-45926 gave the file the bootstrap profile, and its tests now run for the first time in a long while.

Under load, a different few fail on each run:
- run 1 at -n 4: 2 failed;
- run 2 at -n 4: 6 failed;
- run 1 serial: 1 failed;
- run 2 serial: 3 failed.

Every node that failed in one run passed in another. The assertions involved:
- repaint and refresh counters (`assert 50 == 1`, `assert 16 == 13`, `assert 0 == 1`);
- a status copy that had not updated yet (`'Reload' in ...`);
- an operation still `preparing` where `outcome_unknown` was expected;
- one `SnapshotError: launch_unavailable` in the private-profile child of `test_paint_elapsed_repaints_only_when_the_status_copy_moves`. That child also failed before the marker, and passed in CI.

It has not been established whether these are test timing assumptions or product races.

## Acceptance Criteria
- [ ] Each intermittent failure is traced to its cause, a test timing assumption or a product race, with evidence
- [ ] The file passes repeated runs under load (several runs at -n 4 with other work running) with no intermittent failure, and no assertion is weakened
- [ ] The file runs on a pull-request lane, or the notes say why not
