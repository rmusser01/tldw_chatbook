---
id: TASK-44734
title: >-
  Drain overdue scheduler entries without shifting the remaining list once per
  job
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:49'
updated_date: '2026-12-12 23:52'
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
- [x] #1 Equal timestamps retain their order; due, malformed and future entries produce the same emitted jobs and retained queue contents.
- [x] #2 For 128, 512 and 2,048 overdue jobs the number of moved/visited references for a single drain is bounded by a constant times N. A future head does not traverse the rest of the queue.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/077-server-offloaded-scheduled-agent-tasks.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Scheduling/scheduler/queue.py and add or run the focused regression before modifying production code.
2. Walk the due prefix and remove it once, or use a representation with equivalent stable order. Target O(N+D) worst-case for one drain and unchanged O(1) for an idle head.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: For 128, 512 and 2,048 overdue jobs the number of moved/visited references for a single drain is bounded by a constant times N. A future head does not traverse the rest of the queue.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 59 scheduler loop tests passed. The scaling test accounts for reference movement at 128, 512 and 2,048 due items and preserves equal-deadline order. The diagnostic pin records the same ID and timestamp fields. [Implementation PR #3923](https://github.com/rmusser01/tldw_chatbook/pull/3923).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Scheduling/test_scheduler_loop.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
