---
id: TASK-44734
title: >-
  Drain overdue scheduler entries without shifting the remaining list once per
  job
status: To Do
assignee: []
created_date: '2026-12-03 01:49'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Scheduling/scheduler/queue.py:176'
  - 'tldw_chatbook/Scheduling/scheduler/loop.py:780'
  - 'tldw_chatbook/app_service_wiring.py:2795'
  - 'Tests/Scheduling/test_scheduler_loop.py:327'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit queue-drain (P2).

SchedulerLoop.tick calls PriorityQueue.pop_due. Each of D due/discarded entries in a sorted queue of N uses list.pop(0), shifting D(2N−D−1)/2 pointers. With all entries due, a counting list on the real load/pop_due path recorded 8,128, 130,816 and 2,096,128 shifts for N=128, 512 and 2,048. This is a burst cost at startup/catch-up; an idle head already costs O(1).

Walk the due prefix and remove it once, or use a representation with equivalent stable order. Target O(N+D) worst-case for one drain and unchanged O(1) for an idle head.

Related work and boundaries

ADR-077 governs owner selection. TASK-38607 covers malformed timestamps and #3912 covers acknowledged scheduler mutations.

Evidence locations

- tldw_chatbook/Scheduling/scheduler/queue.py:176
- tldw_chatbook/Scheduling/scheduler/loop.py:780
- tldw_chatbook/app_service_wiring.py:2795
- Tests/Scheduling/test_scheduler_loop.py:327
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Equal timestamps retain their order; due, malformed and future entries produce the same emitted jobs and retained queue contents.
- [ ] #2 For 128, 512 and 2,048 overdue jobs the number of moved/visited references for a single drain is bounded by a constant times N. A future head does not traverse the rest of the queue.
<!-- AC:END -->
