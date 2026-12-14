---
id: TASK-45710
title: Add stateful model checking for workflow, sync, and backup protocols
status: To Do
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - testing
  - verification
  - agents
  - backup
dependencies: []
references:
  - Docs/Architecture/agent-runtime.md
  - Docs/Architecture/notes-sync.md
  - Docs/Architecture/backup-recovery.md
  - .github/workflows/merge-queue.yml
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The hardest regressions in `tldw_chatbook` occur in multi-step concurrency and recovery state machines — Console workflow admission/claim/pause/stop/recovery, review-first bidirectional Notes sync journaling, and Backup/Recovery admission fences and rollback. Hand-written scenario tests explore only the interleavings an author anticipates, leaving subtle state transitions untested until production or soak failures expose them.

Introduce stateful property-based model checking (`hypothesis.stateful.RuleBasedStateMachine`) — and optional concise formal protocol specs where warranted — for the highest-risk state machines so arbitrary operation sequences and fault injections are explored systematically.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Explicit state invariants (safety properties such as no lost claims, no silent conflict overwrite, no rollback corruption, and idempotent recovery after crash/cancel) are documented for the selected core protocols: Console workflow lifecycle, Notes sync executor/reconciler, and Backup/Recovery admission & rollback.
- [ ] #2 Executable `RuleBasedStateMachine` suites run against the real protocol implementations (with controlled fault injection for mid-operation failures, cancellations, and stale revisions) and verify every declared invariant across randomized action traces.
- [ ] #3 The stateful suites run deterministically (bounded example budget for PR CI, deeper budget available for nightly/local runs) and are wired into the appropriate test workflow.
- [ ] #4 Any real protocol invariant violations discovered during model checking are either fixed with regression tests or tracked as explicit follow-up Backlog tasks.
<!-- AC:END -->
