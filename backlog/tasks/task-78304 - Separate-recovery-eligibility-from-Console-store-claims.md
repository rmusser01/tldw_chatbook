---
id: TASK-78304
title: Separate recovery eligibility from Console store claims
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78300
labels:
- refactor-2026-12-31
- phase-2b
- console
priority: high
references:
- tldw_chatbook/Chat/console_chat_store.py
- Tests/Chat/test_console_dispatch_recovery.py
- Tests/Chat/test_console_dispatch_recovery_relaunch.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
- backlog/decisions/345-console-run-hooks.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Read-only recovery decisions are interleaved with claim and release operations in the store. They should be independently testable without weakening exclusion between competing clients.

Roadmap section 2B at dev 8a51e84cb6. Requires TASK-78300. The matrix establishes the current claim and interruption behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Presentation and eligibility decisions accept recorded recovery state and return the same result for missing, active, held elsewhere, expired and hydrated records without writing state.
- [ ] #2 The live store still owns claim, release, freshness and queue hydration. Two synchronized contenders for the same action yield one winner and one refusal.
- [ ] #3 Reopening a file-backed store and replaying a stale release cannot free a newer claim. A valid release makes the action available as before.
- [ ] #4 Through-store tests and direct decision tests agree. No second state machine or additional database connection is introduced.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
