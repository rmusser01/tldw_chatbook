---
id: TASK-78308
title: Separate native child settlement from reply preparation
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78307
labels:
- refactor-2026-12-31
- phase-2c
- agents
priority: high
references:
- tldw_chatbook/Chat/console_agent_preparation.py
- tldw_chatbook/Chat/console_agent_bridge.py
- Tests/Chat/test_console_agent_bridge_cancel_all.py
- Tests/Architecture/test_console_fleet_ownership.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/250-application-services-bundle.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Child completion shares mutable state with progress callbacks and fleet teardown. Make cleanup and visible terminal events deterministic when a child settles late.

Roadmap section 2C at dev 8a51e84cb6. Requires TASK-78307. Child completion reports through the per-run observer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Completion, cancellation and error paths use one per-run settlement owner. The existing fleet coordinator retains its authority and child identities.
- [ ] #2 A child finishing before its parent, after cancellation and during parent teardown releases its bookkeeping once. An unrelated session is unaffected.
- [ ] #3 Duplicate and late callbacks cannot double-count a child or publish an extra terminal or change-review event. A subsequent turn starts with no stale child state.
- [ ] #4 Direct tests and the live bridge exercise these orderings with controlled completion signals. Preserve existing fleet and runtime ownership assertions.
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
