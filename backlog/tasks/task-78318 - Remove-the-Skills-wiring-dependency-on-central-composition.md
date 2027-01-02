---
id: TASK-78318
title: Remove the Skills wiring dependency on central composition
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
- tldw_chatbook/app_skill_wiring.py
- tldw_chatbook/app_service_wiring.py
- Tests/Architecture/test_app_extracted_patch_targets.py
- Tests/Performance/test_app_wiring_held_pointer_currentness.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Skill setup reads back through the module composing it. Isolate factory inputs without broadening skill availability or caching the wrong workspace.

Roadmap section 3 at dev 8a51e84cb6. Requires TASK-78316. Reuse the Calendar factory boundary and import-order checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Skills wiring can be imported and configured without reaching app_service_wiring globals in any import mode.
- [ ] #2 Tests exercise unconfigured and configured services, lazy creation, changed workspace and invalidated trust source. Stale capabilities cannot become active.
- [ ] #3 Real composition uses the supplied factory or existing lower-level definition. The patch-site test fails when this dependency is bypassed.
- [ ] #4 Before and after import graphs show the removed edge. No eager tool catalog or startup budget regression is introduced.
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
