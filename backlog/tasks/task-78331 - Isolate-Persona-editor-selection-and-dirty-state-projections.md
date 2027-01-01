---
id: TASK-78331
title: Isolate Persona editor selection and dirty-state projections
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-4b
- ui
priority: medium
references:
- tldw_chatbook/UI/Screens/personas_screen.py
- Tests/UI/test_personas_editor_save_in_place.py
- Tests/UI/test_personas_character_editor_validation.py
- Tests/UI/test_personas_persona_editor_validation.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/126-complete-local-backup-and-recovery.md
- backlog/decisions/250-application-services-bundle.md
- backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Personas screen mixes state decisions with Textual focus and storage callbacks. Limit this slice to which editor owns the selection and pending edits. Do not create a parallel host service if one is present on the merge base.

Roadmap section 4B at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The current selection, draft ownership and dirty or invalid state can be derived without constructing a Textual app. Reuse any app-free owner already delivered under ADR-385.
- [ ] #2 Switching between a character and persona during delayed save or validation cannot publish a stale result to the new editor. Selection and unsaved edits match the baseline.
- [ ] #3 A mounted test covers save in place, declined navigation and failed validation with focus restored to the correct field. The public backup-state answers remain unchanged.
- [ ] #4 Keep persistence, navigation policy and unsaved-dialog fixes with the existing owners including TASK-43116. No route flip, new UI or duplicate service is included.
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
