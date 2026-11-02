---
id: TASK-38578
title: 'Automation monitor-mode silent skip'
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
Close hermes-parity gap F4: chatbook always pays the model call even when nothing
in the automation's scope changed. Monitor-mode (opt-in per definition via run
state) digests the retrieval result set between the executor's retrieval and its
generation call — one retrieval, never two — and records the run as
`skipped`/`no_change` with zero model calls when the digest is unchanged. Fail-open
on any digest error. Requires the new executor→handler skip channel (the handler
today maps every executor outcome to `completed`) and the order-stable digest from
TASK-38576. The snippet-window blind spot is accepted and documented in ADR-238.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With `monitor.enabled` set, an unchanged stored digest makes the run record `status="skipped"`, `outcome="no_change"`, update `watermark.last_success`, and spend zero generation calls (mock-verified)
- [ ] #2 A changed digest proceeds to generation with the SAME retrieved results (no second retrieval) and stores the new digest + timestamp after the run
- [ ] #3 The skip reaches the handler through an explicit ExecutionOutcome skip signal mapped to `automation_run_skipped`, silent under the existing `on_skip` gate
- [ ] #4 Any digest/retrieval error fails open to a normal run (logged); monitor off (the default) changes nothing
- [ ] #5 The digest is order-stable and includes per-item modification timestamps when available; the blind spot is noted in the task's implementation notes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/238-automation-run-intelligence-local-execution-state.md
Reason: implements ADR-238 decision 4 (monitor-mode) incl. the accepted digest blind spot.

Executed from the plan: `Docs/superpowers/plans/2026-10-18-scheduling-run-intelligence.md`
(Task 3). Spec: `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md`.
<!-- SECTION:PLAN:END -->
