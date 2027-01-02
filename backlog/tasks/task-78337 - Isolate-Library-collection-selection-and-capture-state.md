---
id: TASK-78337
title: Isolate Library collection selection and capture state
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-4a
- library
priority: low
references:
- tldw_chatbook/UI/Library_Modules/library_collections_controller.py
- tldw_chatbook/UI/Screens/library_screen.py
- Tests/Architecture/test_library_collections_wiring.py
- Tests/UI/test_library_collections_characterization.py
- Tests/UI/test_library_collections_capture_controller.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The screen and the Collections controller share responsibility for collection selection and capture state. Separate the local decision from the shell so it can be tested with a real controller and a small typed host. The primary controller construction in LibraryScreen contains 5 lambdas at the review head. Count the live subset for this behavior before moving it.

Roadmap section 4A at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Identify each remaining screen callback for collection selection and capture state, including current patch targets. A real controller exercises the selected behavior without constructing or faking LibraryScreen.
- [ ] #2 A delayed capture or saved-search completion cannot retarget another collection. Back navigation restores the original collection and focus.
- [ ] #3 A mounted test covers the same interaction and checks the final selection and focus after callbacks settle. A deliberate stale delivery is observable in the test.
- [ ] #4 Eliminate the obsolete callbacks and unbound fake calls for this behavior across the whole wiring path. Update the applicable inventories with no added equivalent accessors. Keep capture, saved-search and storage operations with their existing owners. Service wiring is outside this change.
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
