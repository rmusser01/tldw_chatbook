---
id: TASK-41278
title: Store queued delegation receipts and qualify AgentRuns recovery
status: Done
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
- [x] #1 A queued entry is accepted once and conflicting ownership cannot authorize execution.
- [x] #2 Confirmed terminal state and its settlement proof commit together in the original run store.
- [x] #3 Backup and Restore validate fresh and upgraded databases while preserving AgentRuns history.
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
`DB/queued_run_storage.py` commits the acceptance receipt, the run and its allowance in one transaction, for saved and in-memory stores. AgentRuns schema 34 adds the receipt fields and an index on the queue entry (`agent_runs_v33_to_v34_queued_delegation.sql`). The backup and restore catalogs know the new schema.

- **Accepted once.** `Tests/DB/test_queued_agent_delegation.py` covers duplicate entries, changed ownership and restart lookups, which never authorize a launch.
- **Settlement.** The same file covers the exact receipt, the first result being kept, and commit failures.
- **Backup and Restore.** `Tests/Backup_Recovery/test_agent_runs_recovery_schema.py` covers fresh and upgraded databases, kept history and a cancelled migration. The full backup, restore and second backup in `test_workflow_recovery_schema.py` passed on 2026-12-23 with its time limits lifted. On a loaded machine it hits them, on unmodified dev too.

- **Phone imports.** The schema was renumbered from 32 to 34 when `dev`'s phone work took 32 and 33. An import finished at 33 still counts after the upgrade: `Tests/Backup_Recovery/test_mobile_public_operator.py` raises a store's schema after a real import and starts again. One captured but not finished before the upgrade stays refused, with its rollback available.

ADR: backlog/decisions/137-queued-console-agent-delegation.md

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
