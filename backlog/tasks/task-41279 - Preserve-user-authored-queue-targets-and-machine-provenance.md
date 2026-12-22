---
id: TASK-41279
title: Preserve user-authored queue targets and machine provenance
status: In Progress
created_date: 2026-12-11 20:46
dependencies:
- TASK-41278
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
Let users choose the executor of an admitted queued prompt while keeping hook and native correction entries on their existing Main path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Waiting user prompts retain a stable named-agent target across text edits; claimed prompts refuse target edits.
- [x] #2 Hook and native correction entries stay Main-only and preserve their original receipt and counters.
- [x] #3 If queue ownership ends before enqueue, a named draft stays intact and never sends to Main by fallback.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/137-queued-console-agent-delegation.md
Reason: The queue admission contract now carries explicit target and trusted authorship.

1. Add failing target mutation, machine provenance and named fallback regressions.
2. Carry detached session target custody to queue admission and enforce provenance at mutation and claim.
3. Run the targeted queue, correction and received-input regressions.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Queue entries retain an authored definition ID across text edits. The received
input path checks the target and draft together and refuses a named draft if the
queue ends. Hook and native correction admissions carry machine provenance and
reject retargeting. Named execution is wired in later slices.

The six planned Task 2 files passed all 165 tests. The Chat Sync, transcript and
architecture regression selection passed 311 tests. Replaced the stale queue
persistence fake with the real SQLite harness. The Sync malformed-row fixture now
seeds its row with both relevant triggers disabled only in its disposable test DB.

ADR: backlog/decisions/137-queued-console-agent-delegation.md
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
