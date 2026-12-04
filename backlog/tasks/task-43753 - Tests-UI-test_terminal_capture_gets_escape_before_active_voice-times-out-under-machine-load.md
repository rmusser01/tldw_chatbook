---
id: TASK-43753
title: "Tests/UI test_terminal_capture_gets_escape_before_active_voice times out under machine load"
status: To Do
assignee: []
created_date: '2026-12-03 08:16'
updated_date: '2026-12-03 08:16'
labels:
- follow-up
- tests
- flaky
- ui
priority: low
references:
- Tests/UI/test_console_terminal_return_input.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seen in PR #3859's local gate (dev b6af34c6f1) at a load average of about 28: `Tests/UI/test_console_terminal_return_input.py::test_terminal_capture_gets_escape_before_active_voice` failed with "Timed out waiting for #console-terminal-viewport". It passed 3 of 3 alone on the same tree. Recorded in review round 1 of TASK-33621.209 (2026-12-01).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test waits for the terminal viewport by a condition, not a fixed time, or its cause under load is named with evidence
- [ ] #2 It passes in a gate at a load average of about 30
<!-- AC:END -->
