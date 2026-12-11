---
id: TASK-45880
title: Collapsed-Character send test waits a fixed second for the end-of-run scope publication
status: To Do
assignee: []
created_date: '2026-12-11 06:15'
labels:
  - follow-up
  - flaky-test
  - console
dependencies: []
priority: medium
references:
  - Tests/UI/test_console_character_section_collapsed_render.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_send_with_the_character_section_collapsed_renders_nothing_there` failed in CI on PR #4068's head 12dda32003 (UI Fast Lane 13, 2026-12-11), with `the send published no loaded Character scope for its conversation; observed []` at line 178. The PR does not touch the Character section or this file. On the same head the file passed 3 of 3 runs locally (load 9).

After the run ends, the test waits a fixed `pilot.pause(1.0)` for "the reply's end-of-run syncs" to check the Character scope again, then asserts that a loaded, idle scope was published. The CI child's send stages ran slowly (`controller_submit` began at 1034 ms), so one second may not cover the publication on a loaded runner. The file is on the UI fast lane, so a red blocks unrelated PRs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test waits for the publication it asserts, bounded by a timeout that names what never happened, instead of a fixed pause
- [ ] #2 The assertion still fails when the end-of-run sync publishes no loaded scope (negative control)
- [ ] #3 The file passes 20 of 20 runs under 4 concurrent loops on a loaded machine
<!-- AC:END -->
