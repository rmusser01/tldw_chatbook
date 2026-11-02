---
id: TASK-38579
title: 'Automation dispatch retry ladder and incident seam'
status: To Do
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-10-18 17:40'
labels:
  - scheduling
  - parity
dependencies:
  - TASK-38576
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close hermes-parity gap F5: a transient provider failure burns the whole
occurrence today (TASK-18937 deliberately covers missed-while-closed, not failed
dispatches). Eligible `execution_error` failures re-run at +5/+15/+30 minutes
(`[scheduling] automation_retry_offsets_minutes`); `timed_out` and non-executing
failure classes never ladder. Retries UPDATE the existing run row and spawn
through the executor seam — never through `_dispatch` (the run-slot UNIQUE makes
re-insert a silent no-op) — re-check ownership/armability at fire time, and never
rewrite `next_run_at`. This task also BUILDS the automation incident seam
(`record_task_failure` is never called by the automation handler today): the
incident opens only at ladder exhaustion, failure notifications are suppressed
while a retry is pending, and a successful retry closes any prior incident.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An eligible `execution_error` failure sets `attempt_count`+1 and `next_retry_at` (now + offset), keeps the run non-terminal, suppresses the failure notification, and opens no incident
- [ ] #2 The loop's due-retry check (a new per-tick scan inside the maintenance/execution admission wrappers, honoring the emergency stop) dispatches due retries via UPDATE+spawn with no second run row; a claim collision neither consumes an attempt nor writes the overlap-`skipped` row
- [ ] #3 Ownership transfer or disarm between failure and retry makes the retry stand down; run-now is always a fresh occurrence; `next_run_at` is never rewritten by the ladder
- [ ] #4 Ladder exhaustion terminalizes the run as `failed`, opens the incident via `record_task_failure` with `task_id="automation:<definition_id>"`, and fires the (single) failure notification; a successful retry calls `record_task_success`
- [ ] #5 `timed_out`, `advance_error`, and `bookkeeping_error` never ladder; an interrupted retry terminalizes `failed/interrupted` at startup and does not re-arm; the offsets key sanitizes to positive-float minutes (empty list disables)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/238-automation-run-intelligence-local-execution-state.md
Reason: implements ADR-238 decision 4 (retry ladder + incident seam) with new loop behavior.

Executed from the plan: `Docs/superpowers/plans/2026-10-18-scheduling-run-intelligence.md`
(Task 4). Spec: `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md`.
<!-- SECTION:PLAN:END -->
