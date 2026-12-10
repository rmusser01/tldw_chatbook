---
id: TASK-45642
title: test_waiting_conversation_precedes_a_busy_producers_next_wake fails under load
status: To Do
assignee: []
created_date: '2026-12-10 05:41'
labels:
  - follow-up
  - tests
  - flaky
dependencies: []
priority: low
references:
  - Tests/Chat/test_automatic_wake_scheduling.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Chat/test_automatic_wake_scheduling.py::test_waiting_conversation_precedes_a_busy_producers_next_wake` passes alone (5/5) but fails under load on `assert accepted[waiting_child] < accepted[hot_child]`: the `accepted_at` order of the waiting conversation's wake and the busy producer's next wake comes out reversed.

Measured 2026-12-09 for TASK-45341, with 4 concurrent loops of 5 runs each: 6 of 40 runs failed on dev bc2e80aa78, and 5 of 40 on that branch. Whether the scheduler or the test's timing is wrong is not yet known.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause of the reversed order is found and named: a scheduler ordering bug or a timing assumption in the test
- [ ] #2 If the scheduler is at fault, a waiting conversation's wake is accepted before a busy producer's next wake regardless of load
- [ ] #3 The test passes 40 of 40 runs under 4 concurrent loops of 10 runs each
<!-- AC:END -->
