---
id: TASK-78335
title: Move skill selection and reader state out of LibraryScreen
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-4a
- library
priority: low
references:
- tldw_chatbook/UI/Library_Modules/library_skills_controller.py
- tldw_chatbook/UI/Screens/library_screen.py
- Tests/Architecture/test_library_skills_wiring.py
- Tests/Library/test_library_skills_reader_state.py
- Tests/Library/test_library_skills_state.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The screen and the Skills controller share responsibility for skill selection and reader state. Separate the local decision from the shell so it can be tested with a real controller and a small typed host. The primary controller construction in LibraryScreen contains 40 lambdas at the review head. Count the live subset for this behavior before moving it.

Roadmap section 4A at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Identify each remaining screen callback for skill selection and reader state, including current patch targets. A real controller exercises the selected behavior without constructing or faking LibraryScreen.
- [ ] #2 Switching between builtin and local entries during refresh cannot transfer an old detail, install state or selection to the new skill.
- [ ] #3 A mounted test covers the same interaction and checks the final selection and focus after callbacks settle. A deliberate stale delivery is observable in the test.
- [ ] #4 Eliminate the obsolete callbacks and unbound fake calls for this behavior across the whole wiring path. Update the applicable inventories with no added equivalent accessors. Reuse existing skill browse, builtin and import owners. Coordinate PR #4051 without adding authoring or permission changes.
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
