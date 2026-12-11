---
id: TASK-45642
title: test_waiting_conversation_precedes_a_busy_producers_next_wake fails under load
status: Done
assignee:
  - '@claude'
created_date: '2026-12-10 05:41'
updated_date: '2026-12-10 22:36'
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
- [x] #1 The cause of the reversed order is found and named: a scheduler ordering bug or a timing assumption in the test
- [x] #2 If the scheduler is at fault, a waiting conversation's wake is accepted before a busy producer's next wake regardless of load
- [x] #3 The test passes 40 of 40 runs under 4 concurrent loops of 10 runs each
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Instrument the test (temporary probe, never committed): record slot claims, releases and accepts per conversation; reproduce under 4 concurrent loops.
2. Name the cause: compare the claim (admission) order with the acceptance order in the failing runs.
3. If admission is unfair, fix the scheduler; if admission is fair and acceptance races, remove the race from the test without weakening its assertion, and show the test still fails when fairness is disabled (negative control).
4. 4 concurrent loops of 10 runs, 40/40 required.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cause (#1): a timing assumption in the test, not a scheduler bug. A temporary probe recorded every slot claim, release and `accept` (4 concurrent loops of 10). In all 40 runs the scheduler admitted the waiting conversation first, claiming its slot 0.2-4 ms before the busy producer's next wake. In the 7 failing runs the producer then reached `accept` 40-70 ms earlier anyway. With `gate.set()` both slots free almost together, so both wakes run concurrently, and their acceptance order follows each delivery's preparation speed. That preparation is the worker-thread AgentRuns calls and submit preparation. ADR-135 rule 6 orders admission (round-robin, a producer that finished a wake joins the end of the queue), not the acceptance of two wakes already admitted together. TASK-33432 had moved the assertion from provider-payload order to `accepted_at` for the same reason, and `accepted_at` is downstream of the same race.

#2: the scheduler is not at fault (40/40 fair admissions), so there is no scheduler change. The test still guards fairness. With the join-the-back step in `accept()` temporarily disabled, the fixed test failed 5/5 on `assert accepted[waiting_child] < accepted[hot_child]`, then the code was reverted.

Fix (test-only): the second wake keeps its slot, held after its stream yields, until the producer's freed slot has been taken and accepted (the third payload). The waiting conversation and the producer's next wake then always contend for one slot. The `accepted_at` assertion and the exactly-once notice assertions are unchanged.

Evidence (#3), 4 concurrent pytest processes, 10 runs each, labels blfleet-L1..L4:
- Base 9fc2b5ae5b: 34/40 passed, 6 failed on `assert accepted[waiting_child] < accepted[hot_child]`.
- Head: 40/40 passed.

Files: `Tests/Chat/test_automatic_wake_scheduling.py`. Lesson appended to "Wake fairness is observed at admission" in `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
