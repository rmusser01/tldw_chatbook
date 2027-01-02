---
id: TASK-78352
title: Validate complexity reporting against moves and import cycles
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78351
labels:
- refactor-2026-12-31
- phase-6c
- architecture
priority: medium
references:
- Docs/QA/architecture-review-2026-10-25/scripts/analyze.py
- Tests/Architecture/test_agents_chat_boundary.py
- Tests/Architecture/test_layer_direction.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A future regression check should detect a new executable dependency or relocated large function without flagging pure renames and type-only references.

Roadmap section 6C at dev 8a51e84cb6. Requires TASK-78351. Test the report output and its supported move semantics.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Deterministic fixtures distinguish a new top-level back-edge, a function-level cycle, a type-only edge and imports reachable only on module launch. Each has explicit expected pairs and component counts.
- [ ] #2 Function fixtures distinguish a rename, a moved oversized body, nested helpers and a genuine split. Moving callbacks wholesale cannot show an unearned reduction.
- [ ] #3 Negative controls fail when typing edges leak in or a destination is omitted. Compare against a documented sample of recent merged refactors and report false positives and misses.
- [ ] #4 Publish a recommendation with examples and measured cost. A mandatory check or changed CI policy remains a separate ADR-backed decision.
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
