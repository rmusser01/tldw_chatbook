---
id: TASK-78316
title: Remove the Calendar wiring dependency on central composition
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-3
- architecture
priority: high
references:
- tldw_chatbook/app_service_wiring.py
- tldw_chatbook/app_calendar_wiring.py
- Tests/Calendar/test_calendar_app_wiring.py
- Tests/Architecture/test_app_extracted_patch_targets.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The app composition module imports Calendar wiring which in turn imports the composition module for factories. Break this two-way relationship while preserving lazy initialization.

Roadmap section 3 at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice. Coordinate PR #4687 on the Calendar service.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The Calendar module reaches only the needed factory inputs. No top-level, lazy or string-based read of app_service_wiring is required by Calendar wiring.
- [ ] #2 Importing either module first in a fresh process works. Unused Calendar services remain unconstructed at startup and the first request sees the correct local, server and scope instances.
- [ ] #3 Tests observe factory substitution at the actual call site, including failed initialization. Record the removed graph edge and verify boot budgets and read-only application service identities.
- [ ] #4 Coordinate Calendar host work separately. This change does not implement a second Calendar service or client.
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
