---
id: TASK-41278
title: Store queued delegation receipts and qualify AgentRuns recovery
status: In Progress
created_date: 2026-12-11 20:22
assignee:
- '@codex'
labels:
- console
- agents
references:
- backlog/decisions/137-queued-console-agent-delegation.md
- Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give each accepted queued delegation one recoverable run and allowance. Preserve Backup and Restore compatibility for the updated AgentRuns schema.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A queued entry is accepted once and conflicting ownership cannot authorize execution.
- [ ] #2 Confirmed terminal state and its settlement proof commit together in the original run store.
- [ ] #3 Backup and Restore validate fresh and upgraded databases while preserving AgentRuns history.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/137-queued-console-agent-delegation.md
Reason: The queued acceptance receipt extends the existing run and recovery storage contracts.

1. Run the new receipt and recovery migration tests red.
2. Implement the shared atomic receipt, scope checks, settlement marker and in-memory lifetime.
3. Add the exact recovery catalogs and bounded migration from the current schema.
4. Run Task 1's focused storage, recovery and module-size verification.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
