---
id: TASK-78350
title: Make file picker fallback failures explicit
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78349
labels:
- refactor-2026-12-31
- phase-6a
- ui
priority: medium
references:
- tldw_chatbook/Widgets/enhanced_file_picker.py
- Tests/UI/test_file_picker_bookmarks_lazy.py
- Tests/UI/test_file_picker_start_dir.py
- Tests/UI/test_file_picker_progressive.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/029-local-private-data-boundary.md
- backlog/decisions/150-design-token-system-and-design-language.md
- backlog/decisions/161-component-pattern-library.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The enhanced picker contained 23 silent broad catches at the review head. Distinguish a harmless stale UI refresh from a failed user action without flooding the user with notifications.

Roadmap section 6A at dev 8a51e84cb6. Requires TASK-78349. Use the classified picker cases and expected behavior from the inventory.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Account for each remaining silent catch in this file, including selection, navigation, start-directory, bookmark and focus paths. State the expected failure and necessary fallback.
- [ ] #2 Controlled missing widgets, inaccessible locations and stale directory completions keep the previous valid selection or return the documented fallback. No failed operation is reported as successful.
- [ ] #3 Unexpected errors at application boundaries are distinguishable from the expected fallback. Diagnostics and visible copy contain no private paths, credentials or untrusted markup. Cancellation remains observable.
- [ ] #4 Real picker tests show no repeated notification on refresh or focus theft. Remaining best-effort catches have a specific reason and a regression case, with the change in count recorded.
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
