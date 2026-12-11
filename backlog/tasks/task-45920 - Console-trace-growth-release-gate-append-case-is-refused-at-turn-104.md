---
id: TASK-45920
title: Console trace growth release gate append case is refused at turn 104
status: To Do
assignee: []
created_date: '2026-12-11 12:27'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45911
priority: medium
references:
  - Tests/Benchmarks/test_console_trace_growth.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone.
- test_console_trace_growth.py::test_console_trace_growth_release_gate[append]: TraceSurfaceChangeRefused, 'append dispatch failed at turn 104 with 104 active items'.
(The 18 test_character_qualification_fixture.py reds in the same sweep were the runner's basetemp outside the OS temp directory; they pass under pytest's default basetemp.)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [ ] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->
