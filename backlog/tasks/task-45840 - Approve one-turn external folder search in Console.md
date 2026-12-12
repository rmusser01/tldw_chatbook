---
id: TASK-45840
title: Approve one-turn external folder search in Console
status: In Progress
assignee:
  - '@codex'
created_date: '2026-12-10'
labels:
  - console
  - files
  - approvals
dependencies: []
---

## Description

Let a user in a named Console workspace give the assistant temporary access to search and read selected folders during one turn.

## Acceptance Criteria

- [x] The live Console turn gains a finite read claim for the approved directory, can coexist with unrelated work, and retains custody through physical drain.
- [x] One exact folder review covers the approved search and match reads during that attempt.
- [x] Scoped files, work limits, policy, and the approved provider route determine what evidence is published.

## References

- [ADR-382](../decisions/382-console-approved-external-folder-access.md)
- [Implementation plan](../../Docs/superpowers/plans/2026-12-10-console-external-folder-access.md)

## Implementation Plan

Execute tasks 1–3 in the [implementation plan](../../Docs/superpowers/plans/2026-12-10-console-external-folder-access.md), starting with the failing live Console read-claim test. [ADR-382](../decisions/382-console-approved-external-folder-access.md) defines the additional finite read coverage and reviewed authority.

## Implementation Notes

The live Console test initially reproduced a busy refusal for a parent folder containing the turn's own writable project. After finite read admission was added, the claim gate passed all 84 tests. The tests cover another writer, unrelated work, and retention until physical return after Stop.

The typed folder review, existing approval journeys, and design-token checks passed all 29 tests. The mounted card was exercised at 80 × 24 and 120 × 36.

The scoped worker and originating Console turn passed 127 targeted tests. The macOS native worker handled bounded zero-hit search and verified match reads, the live read policy took effect before release, and the provider dispatch test withheld evidence when the endpoint path changed. The worker requires descriptor-relative iteration and no-follow opens.

The mounted card binds each queued gesture to the selection displayed at press time. A regression test first reproduced approval of a newer selection from an older gesture, then verified that the older gesture leaves the newer selection pending.

Review regressions verify that all searched roots are checked at release, both hook systems receive status metadata, and the actual transport pins the reviewed endpoint under Capture On. The selected destination also applies to citation repair and model-based response checks.

The PR review follow-up suppresses alternate approval summaries after scoped evidence enters a turn and keeps routine AgentRuns and run-log records free of that evidence. Normal chat history and enabled explicit trace capture retain the approved content. Per-call cancellation, live chat tool overrides, destination revisions, and native cleanup custody now gate that scope. Follow-up reads claim the matched file, and bounded scans preserve the actual stopping reason and valid native filenames. These changes implement the existing ADR-382 authority and diagnostics rules.
