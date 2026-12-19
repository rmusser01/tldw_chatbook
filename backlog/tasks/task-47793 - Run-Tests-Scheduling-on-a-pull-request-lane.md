---
id: TASK-47793
title: Run Tests/Scheduling on a pull-request lane
status: To Do
created_date: 2026-12-18 22:40
labels:
- tests
- ci
- scheduling
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
No pull-request lane runs Tests/Scheduling (51 test files): nothing under .github/workflows or scripts names the directory. A real-app wiring test there, test_the_real_app_wiring_getter_reads_chachanotes_db_live_not_frozen_at_boot, was failing on dev when found (9408f19d0d, 2026-12-18; the quit-time close it trips came in with TASK-38955 on 2026-11-05) until TASK-47792, and no PR saw it. TASK-46527 was the same shape in Tests/Chat. The directory should run where a change that breaks it is caught before merge.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Tests/Scheduling runs on a pull-request lane (the light tier's affected-test selection or a named lane), or the notes record why a lane is not worth its cost with measured runtime
- [ ] #2 The directory passes on that lane on dev before it is gated, with any red named and fixed or filed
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
