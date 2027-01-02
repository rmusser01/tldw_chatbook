---
id: TASK-78317
title: Remove the Kanban wiring dependency on central composition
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
- tldw_chatbook/app_service_wiring.py
- tldw_chatbook/app_kanban_wiring.py
- Tests/Architecture/test_app_extracted_patch_targets.py
- Tests/Architecture/test_application_services_bundle.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Kanban wiring reads its own importer's globals. Apply the tested Calendar boundary only to the factories Kanban actually consumes.

Roadmap section 3 at dev 8a51e84cb6. Requires TASK-78316. Reuse the Calendar factory boundary and import-order checks. Coordinate PR #4666 on the Kanban service.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Kanban setup no longer imports or dynamically fetches the central wiring module. Central composition remains the single installation point.
- [ ] #2 A fresh process can import the two modules in either order. Unused Kanban state remains lazy and repeated resolution preserves the expected instance identity.
- [ ] #3 Module patch tests cover the actual factory and an unavailable store. The removed back-edge is visible in the top and executable graphs with no new cycle.
- [ ] #4 The existing boot and application bundle checks pass. Board actions and host-view contracts are unchanged.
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
