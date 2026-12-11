---
id: TASK-46150
title: >-
  Tests: the hook_review case of the interrupt remount live-binding test fails
  on dev
status: To Do
assignee: []
created_date: '2026-12-11 04:30'
labels:
  - console
  - tests
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Chat/test_console_owner_live_bindings.py::test_interrupt_remount_reads_replaced_sink_and_controller_state[hook_review]` fails on dev 5a51ea5a37 (2026-12-11), alone and under `-n 4`: after `park_round_payload("hook_review", ...)` and `remount_head`, the replaced sink receives `None` instead of the parked payload (`assert [None] == [{'round_id': 'live', ...}]`). The file's other ten cases pass.

It is not new: TASK-34100.5.3's notes list the same node among the failures inherited from dev 0923ec0ca2 (2026-10-27), and no task tracks it. Found while running the compaction test files for TASK-33620.1.18.1.11, whose branch fails it identically. The file calls Compact now, so it is in the set a compaction change has to run, and every such run has to explain this red as shared with dev.

Not yet investigated whether the product (the hook review card's remount after a Console remount) or the test's expectation is wrong.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause is identified: either a hook review card is not shown again after a Console remount, or the test pins a contract the product deliberately changed
- [ ] #2 The test passes on its own and under -n 4, and pins the behaviour the cause says is right
<!-- AC:END -->
