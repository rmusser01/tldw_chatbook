---
id: TASK-78319
title: Remove the Collections wiring dependency on central composition
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78316
labels:
- refactor-2026-12-31
- phase-3
- architecture
priority: medium
references:
- tldw_chatbook/app_collections_wiring.py
- tldw_chatbook/app_service_wiring.py
- Tests/Library/test_collections_capture_app_wiring.py
- Tests/Performance/test_app_wiring_held_pointer_currentness.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deferred Collections initialization reaches the app composition module for helpers. Preserve the lifecycle of capture services while removing that reverse dependency.

Roadmap section 3 at dev 8a51e84cb6. Requires TASK-78316. Reuse the Calendar factory boundary and import-order checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No runtime path in Collections wiring imports its composer. Both import orders are covered and neither creates a capture service early.
- [ ] #2 A delayed first resolution followed by a namespace or owner change cannot publish the obsolete result. Repeated current lookups keep the correct identity.
- [ ] #3 Failure and shutdown release partially initialized work exactly once. A recording test follows the actual capture-service creation path.
- [ ] #4 The former reverse edge is gone and startup and patch-target checks remain green. Recompute the full wiring component including any outstanding sibling moves.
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
