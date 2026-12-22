---
id: TASK-41280
title: Launch queued delegation through native child execution
status: In Progress
created_date: 2026-12-11 21:52
dependencies:
- TASK-41278
- TASK-41279
assignee:
- '@claude'
labels:
- console
- agents
references:
- backlog/decisions/137-queued-console-agent-delegation.md
- Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Launch a claimed and user-authored named entry through native child ownership. Keep uncertain acceptance bound to its original attempt for safe read-only reconciliation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A trusted named claim enters the native child provider once with task-only inputs, its original session authority and a matching accepted receipt.
- [ ] #2 Stop All fences the original launch through handle attachment and cleanup retains physical owners until drain.
- [ ] #3 Read-only reconciliation proves matching commit or verified rollback using the original writer and storage. Unreadable or conflicting evidence grants no entry.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/137-queued-console-agent-delegation.md
Reason: Native launch custody and the original-attempt readback contract cross runtime, persistence and queue ownership.

1. Add read-only reconciliation and gated native child regressions.
2. Wire native launch, source and stop custody without starting a primary generation.
3. Run Task 3 regressions and record the coordinator handoff to Task 4.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-22: Ported Tasks 41278-41279 and the read-only launch reconciliation from the Codex worktree (base 7764166b9c) onto dev ea7c6ad61f.

Resolved the Temporary Chat Save gap. `ConsoleChatStore.temporary_save_fence` holds the exact live chat from before the acceptance writer starts until a proved rollback, or until the accepted request's transcript projection settles. The hold is separate from child capacity and does not block Close. Save and Save-and-send both refuse with a retryable explanation.

Verification: the Task 1-3 suites pass on the ported branch, apart from five tests that fail the same way on unmodified dev (four in test_console_chat_start.py, one in test_workflow_recovery_schema.py). The Save path was also run in the real app with a scratch profile. The native launch path is not wired yet, so the refusal was exercised by tests only.

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
