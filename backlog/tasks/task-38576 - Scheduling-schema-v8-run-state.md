---
id: TASK-38576
title: 'Scheduling schema v8: automation run-state table and ladder columns'
status: To Do
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-10-18 17:40'
labels:
  - scheduling
  - parity
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Storage foundation for automation run intelligence (ADR-238; hermes-parity gaps
F2-F5 in `qa/hermes-parity-2026-10-18/report.md`). Adds the `automation_run_state`
KV table (watermarks, monitor digests, scratch notepad — local execution state that
never syncs) and the retry-ladder columns (`attempt_count`, `next_retry_at`,
`retry_exhausted`) on `automation_runs`, registered at all three write/validation
sites (migration DDL, `_AUTOMATION_RUN_COLUMNS`, `Scheduling/recovery.py`'s captured
layout), plus the `RunStateService` and the order-stable retrieval digest function
that the continuity/monitor/ladder tasks consume.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Fresh and v7-upgraded DBs reach schema version 8 with the `automation_run_state` table and the three ladder columns; the fresh-DB version floor pin moves to 8
- [ ] #2 Writes to the new run columns pass `_validate_kwargs`, and `Scheduling/recovery.py` validates a captured v8 layout (backup/recovery does not drift)
- [ ] #3 RunStateService enforces reserved keys and the 8 KiB value bound, round-trips JSON values, and fails soft (a state write failure logs and never fails a run)
- [ ] #4 `digest_retrieval_results` is stable under retrieval-result reordering (sorted by source/chunk id, not row order) and includes per-item modification timestamps when the result rows expose them
- [ ] #5 Migration is idempotent and structurally self-detecting per the chain's conventions, with direct v7→v8 and rollback round-trip tests
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/238-automation-run-intelligence-local-execution-state.md
Reason: new stored state and a data-ownership ruling (run state is local, never syncs).

Executed from the plan: `Docs/superpowers/plans/2026-10-18-scheduling-run-intelligence.md`
(Task 1). Spec: `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md`.
<!-- SECTION:PLAN:END -->
