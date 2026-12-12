---
id: TASK-46319
title: Remove the HeldMcpRead test helper once its last user stops using it
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - console
  - tests
  - cleanup
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`HeldMcpRead` in `Tests/UI/test_console_send_admission_off_pump.py` (line 56-86 on origin/dev 87e7233194) is a test double that, by its own docstring, no longer holds any read (TASK-42140). Its frame-name match is stale, and its instance assignment makes the MCP service non-stock, so the Console refuses the send before any MCP read happens. On dev its only user is `Tests/UI/test_console_fallback_pressed_draft.py` (import line 23, use line 68). PR #4156 (TASK-42240) re-pins that file to the stock Send route and drops the use. After that the class has no users, and it stays a trap for the next test that reaches for it expecting a held read.

Cost note: `scripts/ci/tier_policy.select_changes` for a change to the off-pump file returns 53 targets. It samples 8 of the file's importers and reports skipping more; 12 test files reference it. Removing the class by itself starts a large CI run for a dead-code change, so it is cheaper alongside another change to that file.

Source: local review of PR #4156 (TASK-42240), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Once no test uses `HeldMcpRead`, the class is gone and no reference to it remains in `Tests/`
- [ ] #2 The off-pump file's own tests and its importers still pass
- [ ] #3 If a user still exists when this is picked up, the task records it and stays open
<!-- AC:END -->
