---
id: TASK-78320
title: Break the app and app_entry import cycle
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-3
- architecture
priority: medium
references:
- tldw_chatbook/app.py
- tldw_chatbook/app_entry.py
- Tests/Architecture/test_recovery_entrypoints.py
- Tests/Packaging/test_app_import_diet_closure.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The static graph counts app.py's module-launch import at line 5735 and app_entry.py's return reference. The first edge is conditional. Separate the two entry paths without treating this as an ordinary startup failure.

Roadmap section 3 at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Fresh processes can import app and app_entry in either order without launching the TUI, opening an extra profile or creating a duplicate app class.
- [ ] #2 Installed launcher and module entry points reach the intended launch routine exactly once. Help, cancellation, error status and recovery handoff retain their existing behavior.
- [ ] #3 Classify launch-only edges separately from normal imports, then show that launching no longer requires a circular reference. Preserve the lazy public re-exports and reject moving the same dependency behind a computed name.
- [ ] #4 Compare the graph before and after, boot checks and targeted startup tests. TASK-34100.16.1.6 owns the behavior of the recovery-mode entry point.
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
