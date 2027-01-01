---
id: TASK-78330
title: Make Library Notes selection and reader state testable without the screen
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-4a
- library
priority: medium
references:
- tldw_chatbook/UI/Library_Modules/library_notes_controller.py
- tldw_chatbook/UI/Screens/library_screen.py
- Tests/UI/test_library_notes_reader.py
- Tests/Architecture/test_library_notes_wiring.py
- Tests/Library/test_library_notes_session.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Notes rendering and selection still rely on screen callbacks. Move the reader decision and its local state to the existing Notes owner without changing reconciliation or the shared shell. The primary controller construction in LibraryScreen contains 94 lambdas at the review head. Count the live subset for this behavior before moving it.

Roadmap section 4A at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A real Notes controller with a typed stand-in processes empty, selected, missing and stale records without a LibraryScreen. Replace relevant fake method calls before moving behavior.
- [ ] #2 A delayed page response after selection, folder or session change preserves the new selection, editor draft, focus and reader width. Mounted tests cover navigation away and back.
- [ ] #3 The shell retains multi-section reader allocation. No change to paging, count ownership under TASK-41806, conflict resolution, recovery journals or persistence.
- [ ] #4 Record callbacks and unbound references across both owners before and after. Remove transfers made obsolete by this change and re-pin the applicable guards. Coordinate PRs #4669 and #4618.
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
